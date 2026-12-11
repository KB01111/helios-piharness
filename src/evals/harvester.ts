import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { FrictionSignalKind, MemoryService, MidTermEpisode } from "../contracts/app-capabilities.js";
import type { TranscriptEntryView } from "../contracts/harness-port.js";
import { BASELINE_PERMISSIONS } from "../contracts/tenant-context.js";
import type { AppDatabase } from "../memory/db.js";
import { sanitizeMemoryText } from "../memory/sanitize.js";
import { redactSecrets } from "../security/secret-redactor.js";
import {
	buildEvalCaseFromTranscript,
	EvalSetError,
	isEvalCaseVisibleToTenant,
	loadEvalSet,
	parseEvalCase,
	redactForEval,
} from "./eval-set.js";
import type { EvalCase, EvalSplit } from "./types.js";

export const STAGED_EVALS_DIRNAME = "staged";

/** Bounded keyset-pagination scan budget for one harvest run (pages of `limit` episodes). */
const MAX_HARVEST_PAGES = 10;

interface EpisodeCursor {
	readonly frictionScore: number;
	readonly createdAt: number;
	readonly id: string;
}

const HIGH_SIGNAL_FRICTION_KINDS: ReadonlySet<FrictionSignalKind> = new Set([
	"user_correction",
	"user_repetition",
	"abandoned_tool_loop",
	"verifier_revised",
	"run_terminated",
]);

const SAFE_ID_PATTERN = /^[a-zA-Z0-9_-]{3,80}$/;

export interface StagedEvalMetadata {
	readonly harvestedAt: number;
	readonly episodeId: string;
	readonly conversationId: string;
	readonly runId: string;
	readonly tenantId: string;
	readonly promptHash: string;
	readonly frictionScore: number;
	readonly frictionKinds: readonly FrictionSignalKind[];
	readonly source: "friction-harvester";
}

export interface StagedEvalRecord {
	readonly id: string;
	readonly filePath: string;
	readonly evalCase: EvalCase;
	readonly meta: StagedEvalMetadata;
}

export interface HarvestReport {
	readonly harvested: readonly StagedEvalRecord[];
	readonly skipped: readonly { readonly episodeId: string; readonly reason: string }[];
}

export interface FrictionEvalHarvesterOptions {
	readonly evalsDir: string;
	readonly memory?: Pick<MemoryService, "listEpisodes" | "listUnconsolidatedEpisodes">;
	readonly appDb?: AppDatabase;
	readonly getTranscript?: (conversationId: string) => Promise<readonly TranscriptEntryView[]>;
	/** Minimum friction score required to harvest an episode (high-signal kinds also qualify). Default 3. */
	readonly minFrictionScore?: number;
	/** Maximum staged eval cases kept per tenant. Default 50. */
	readonly maxPerTenant?: number;
	/** Maximum new cases harvested per invocation. Default 10. */
	readonly maxPerRun?: number;
	readonly now?: () => number;
}

export function normalizePromptHash(prompt: string): string {
	const normalized = prompt.toLowerCase().replace(/\s+/g, " ").trim();
	return crypto.createHash("sha256").update(normalized).digest("hex").slice(0, 24);
}

function scrubText(raw: string): string {
	const secretsScrubbed = redactSecrets(raw).text;
	return redactForEval(secretsScrubbed).trim();
}

function stagedRoot(evalsDir: string): string {
	return path.join(evalsDir, STAGED_EVALS_DIRNAME);
}

function casesRoot(evalsDir: string): string {
	return path.join(evalsDir, "cases");
}

function writeJsonAtomic(filePath: string, data: unknown): void {
	fs.mkdirSync(path.dirname(filePath), { recursive: true });
	const tmp = `${filePath}.${process.pid}.${crypto.randomUUID()}.tmp`;
	fs.writeFileSync(tmp, `${JSON.stringify(data, null, 2)}\n`, "utf8");
	fs.renameSync(tmp, filePath);
}

function resolveSafeStagedPath(evalsDir: string, id: string): string {
	if (!SAFE_ID_PATTERN.test(id) || path.basename(id) !== id) {
		throw new EvalSetError(`Invalid staged eval id "${id}"`);
	}
	const root = path.resolve(stagedRoot(evalsDir));
	const full = path.resolve(root, `${id}.json`);
	if (path.dirname(full) !== root) {
		throw new EvalSetError(`Refusing staged eval path outside root: "${id}"`);
	}
	return full;
}

/** Resolves `<evalsDir>/cases/<id>.json` and asserts it sits directly under the cases root. */
function resolveSafeCasePath(evalsDir: string, id: string): string {
	if (!SAFE_ID_PATTERN.test(id) || path.basename(id) !== id) {
		throw new EvalSetError(`Invalid eval case id "${id}"`);
	}
	const root = path.resolve(casesRoot(evalsDir));
	const full = path.resolve(root, `${id}.json`);
	if (path.dirname(full) !== root) {
		throw new EvalSetError(`Refusing eval case path outside root: "${id}"`);
	}
	return full;
}

function parseStagedFile(filePath: string): StagedEvalRecord | undefined {
	const raw: unknown = JSON.parse(fs.readFileSync(filePath, "utf8"));
	if (typeof raw !== "object" || raw === null) return undefined;
	const envelope = raw as { evalCase?: unknown; meta?: unknown };
	const evalCase = parseEvalCase(envelope.evalCase ?? raw, path.basename(filePath));
	// Bind filename to in-file id: a staged file whose name disagrees with its case id is
	// rejected (undefined) so listing/promotion can never act on a mismatched identity.
	const filenameId = path.basename(filePath).replace(/\.json$/u, "");
	if (filenameId !== evalCase.id) return undefined;
	const meta = envelope.meta as StagedEvalMetadata | undefined;
	return {
		id: evalCase.id,
		filePath,
		evalCase,
		meta: meta ?? {
			harvestedAt: fs.statSync(filePath).mtimeMs,
			episodeId: "",
			conversationId: "",
			runId: "",
			tenantId: evalCase.tenant.tenantId,
			promptHash: normalizePromptHash(evalCase.evalPrompt),
			frictionScore: 0,
			frictionKinds: [],
			source: "friction-harvester",
		},
	};
}

/** Lists staged harvested eval cases under `<evalsDir>/staged/`, optionally filtered by tenantId. */
export function listStagedEvals(evalsDir: string, tenantId?: string): StagedEvalRecord[] {
	const root = stagedRoot(evalsDir);
	if (!evalsDir || !fs.existsSync(root)) return [];
	const files = fs
		.readdirSync(root)
		.filter((name) => name.endsWith(".json"))
		.sort();
	const out: StagedEvalRecord[] = [];
	for (const file of files) {
		const fullPath = path.join(root, file);
		try {
			const parsed = parseStagedFile(fullPath);
			if (!parsed) continue;
			if (tenantId && parsed.meta.tenantId !== tenantId) continue;
			out.push(parsed);
		} catch {
			// Skip corrupted staged files without crashing admin listing
		}
	}
	return out.sort((a, b) => b.meta.harvestedAt - a.meta.harvestedAt || a.id.localeCompare(b.id));
}

export function getStagedEval(evalsDir: string, id: string): StagedEvalRecord | undefined {
	const fullPath = resolveSafeStagedPath(evalsDir, id);
	if (!fs.existsSync(fullPath)) return undefined;
	return parseStagedFile(fullPath);
}

/**
 * Promotes a staged eval case into `<evalsDir>/cases/<id>.json` with explicit split assignment.
 * Only explicit operator action may promote a staged case into `"held_out"`.
 */
export function promoteStagedEval(
	evalsDir: string,
	id: string,
	split: EvalSplit = "evolve",
): { readonly id: string; readonly split: EvalSplit; readonly filePath: string; readonly evalCase: EvalCase } {
	// Destination identity is the validated requested id (never a mismatched in-file id):
	// getStagedEval resolves via the safe staged path, and parseStagedFile refuses files
	// whose basename != in-file case id, so staged.id === id here by construction.
	if (!SAFE_ID_PATTERN.test(id) || path.basename(id) !== id) {
		throw new EvalSetError(`Invalid staged eval id "${id}"`);
	}
	const staged = getStagedEval(evalsDir, id);
	if (!staged) {
		throw new EvalSetError(`Staged eval "${id}" not found`);
	}
	if (staged.id !== id || staged.evalCase.id !== id) {
		throw new EvalSetError(`Refusing to promote staged eval "${id}": in-file case id "${staged.evalCase.id}" differs`);
	}
	// Re-screen for prompt injection before promoting to active eval cases
	const screen = sanitizeMemoryText(staged.evalCase.evalPrompt, { maxChars: 2000 });
	if (screen.flagged) {
		throw new EvalSetError(`Refusing to promote staged eval "${id}": prompt-injection screen flagged (${screen.reasons.join(", ")})`);
	}

	// Promotion keeps the case private by default: tenant is unchanged and no
	// `visibility: "shared"` is granted implicitly (undefined == private).
	const promotedCase: EvalCase = {
		...staged.evalCase,
		split,
	};
	const targetPath = resolveSafeCasePath(evalsDir, id);
	if (fs.existsSync(targetPath)) {
		// Retry-after-partial-promote: a previous attempt may have written the target and
		// crashed before removing the staged file (or vice versa). If the existing target is
		// exactly this promotion, treat it as already promoted and just clean up staging.
		let existing: EvalCase | undefined;
		try {
			existing = parseEvalCase(JSON.parse(fs.readFileSync(targetPath, "utf8")) as unknown, `${id}.json`);
		} catch {
			existing = undefined;
		}
		const isExactRetry =
			existing !== undefined &&
			existing.id === promotedCase.id &&
			existing.split === promotedCase.split &&
			existing.evalPrompt === promotedCase.evalPrompt &&
			existing.tenant.tenantId === promotedCase.tenant.tenantId;
		if (!isExactRetry) {
			throw new EvalSetError(`Eval case "${promotedCase.id}" already exists in active cases`);
		}
		fs.rmSync(staged.filePath, { force: true });
		return { id: promotedCase.id, split, filePath: targetPath, evalCase: existing! };
	}
	writeJsonAtomic(targetPath, promotedCase);
	fs.rmSync(staged.filePath, { force: true });
	return { id: promotedCase.id, split, filePath: targetPath, evalCase: promotedCase };
}

export function deleteStagedEval(evalsDir: string, id: string): boolean {
	const fullPath = resolveSafeStagedPath(evalsDir, id);
	if (!fs.existsSync(fullPath)) return false;
	fs.rmSync(fullPath, { force: true });
	return true;
}

function synthesizeTranscriptFromEpisode(episode: MidTermEpisode): TranscriptEntryView[] {
	const entries: TranscriptEntryView[] = [
		{
			id: "1",
			kind: "pi.user",
			role: "user",
			text: episode.userMessage,
		},
	];
	let seq = 2;
	for (const item of episode.toolTrace) {
		entries.push({
			id: String(seq++),
			kind: "pi.tool_result",
			role: "toolResult",
			toolName: item.toolName,
			toolCallId: item.callId,
			isError: item.isError,
			text: item.resultText ?? "",
		});
	}
	if (episode.assistantSummary) {
		entries.push({
			id: String(seq++),
			kind: "pi.assistant",
			role: "assistant",
			text: episode.assistantSummary,
		});
	}
	return entries;
}

function qualifiesForHarvest(episode: MidTermEpisode, minFrictionScore: number): boolean {
	if (!episode.userMessage || episode.userMessage.trim().length < 4) return false;
	if (episode.frictionScore >= minFrictionScore) return true;
	return episode.frictionSignals.some((s) => HIGH_SIGNAL_FRICTION_KINDS.has(s.kind));
}

/**
 * Automated Friction-to-Eval Harvester (Loop 3).
 *
 * Mines high-friction `midterm_episodes`, reconstructs pre-failure transcript slices,
 * scrubs secrets & PII (`redactSecrets` + `redactForEval`), blocks prompt-injection
 * payloads, deduplicates by normalized prompt hash, enforces per-tenant caps, and
 * stages candidate cases strictly under `<evalsDir>/staged/` with `split: "evolve"`.
 */
export class FrictionEvalHarvester {
	private readonly evalsDir: string;
	private readonly memory?: Pick<MemoryService, "listEpisodes" | "listUnconsolidatedEpisodes">;
	private readonly appDb?: AppDatabase;
	private readonly getTranscript?: (conversationId: string) => Promise<readonly TranscriptEntryView[]>;
	private readonly minFrictionScore: number;
	private readonly maxPerTenant: number;
	private readonly maxPerRun: number;
	private readonly now: () => number;

	constructor(options: FrictionEvalHarvesterOptions) {
		this.evalsDir = options.evalsDir;
		this.memory = options.memory;
		this.appDb = options.appDb;
		this.getTranscript = options.getTranscript;
		this.minFrictionScore = Math.max(1, options.minFrictionScore ?? 3);
		this.maxPerTenant = Math.max(1, options.maxPerTenant ?? 50);
		this.maxPerRun = Math.max(1, options.maxPerRun ?? 10);
		this.now = options.now ?? (() => Date.now());
	}

	/**
	 * Loads one page of candidate episodes in stable order
	 * (`friction_score DESC, created_at DESC, id DESC`) with a keyset cursor on that triple.
	 * No friction/consolidated SQL filter: eligibility (score threshold OR high-signal kind,
	 * including consolidated episodes) is decided solely by `qualifiesForHarvest`, and
	 * already-harvested episodes are skipped by episodeId, so a page full of duplicates can
	 * never starve later eligible episodes — callers keep paging until quota or budget ends.
	 */
	private async loadEpisodePage(
		tenantId: string,
		userId: string | undefined,
		pageSize: number,
		cursor: EpisodeCursor | undefined,
	): Promise<{ readonly episodes: MidTermEpisode[]; readonly nextCursor?: EpisodeCursor }> {
		if (this.appDb) {
			type Row = {
				id: string;
				tenant_id: string;
				user_id: string;
				conversation_id: string;
				run_id: string;
				user_message: string;
				assistant_summary: string;
				tool_trace_json: string;
				friction_signals_json: string;
				friction_score: number;
				consolidated: number;
				created_at: number;
			};
			const where: string[] = ["tenant_id = ?"];
			const params: Array<string | number> = [tenantId];
			if (userId) {
				where.push("user_id = ?");
				params.push(userId);
			}
			if (cursor) {
				where.push(
					"(friction_score < ? OR (friction_score = ? AND created_at < ?) OR (friction_score = ? AND created_at = ? AND id < ?))",
				);
				params.push(cursor.frictionScore, cursor.frictionScore, cursor.createdAt, cursor.frictionScore, cursor.createdAt, cursor.id);
			}
			const rows = this.appDb.db
				.prepare(
					`SELECT * FROM midterm_episodes
					 WHERE ${where.join(" AND ")}
					 ORDER BY friction_score DESC, created_at DESC, id DESC
					 LIMIT ?`,
				)
				.all(...params, pageSize) as Row[];
			const episodes: MidTermEpisode[] = rows.map((row) => ({
				id: row.id,
				tenantId: row.tenant_id,
				userId: row.user_id,
				conversationId: row.conversation_id,
				runId: row.run_id,
				userMessage: row.user_message,
				assistantSummary: row.assistant_summary,
				toolTrace: JSON.parse(row.tool_trace_json),
				frictionSignals: JSON.parse(row.friction_signals_json),
				frictionScore: Number(row.friction_score),
				consolidated: Number(row.consolidated) === 1,
				createdAt: Number(row.created_at),
			}));
			const last = rows[rows.length - 1];
			const nextCursor =
				rows.length === pageSize && last
					? { frictionScore: Number(last.friction_score), createdAt: Number(last.created_at), id: last.id }
					: undefined;
			return { episodes, ...(nextCursor ? { nextCursor } : {}) };
		}
		// Memory fallback has no keyset cursor: serve a single bounded fetch (first page only).
		if (!cursor && this.memory && userId) {
			const episodes = await this.memory.listEpisodes(tenantId, userId, pageSize);
			return { episodes };
		}
		return { episodes: [] };
	}

	async harvest(
		tenantId: string,
		options?: { readonly userId?: string; readonly limit?: number; readonly signal?: AbortSignal },
	): Promise<HarvestReport> {
		const harvested: StagedEvalRecord[] = [];
		const skipped: Array<{ episodeId: string; reason: string }> = [];
		const signal = options?.signal;

		const existingStaged = listStagedEvals(this.evalsDir, tenantId);
		const existingHashes = new Set<string>(existingStaged.map((s) => s.meta.promptHash));
		const existingEpisodeIds = new Set<string>(existingStaged.map((s) => s.meta.episodeId).filter(Boolean));

		// Also deduplicate against active committed eval cases visible to this tenant
		// (its own cases plus explicitly shared fixtures; another tenant's private case
		// must not block this tenant's identical prompt).
		try {
			const active = loadEvalSet(casesRoot(this.evalsDir));
			for (const c of active.cases) {
				if (!isEvalCaseVisibleToTenant(c, tenantId)) continue;
				existingHashes.add(normalizePromptHash(c.evalPrompt));
			}
		} catch {
			// Ignore malformed active cases dir during staging
		}

		let tenantStagedCount = existingStaged.length;
		// `limit` is the page size (semantics preserved); keyset pagination keeps scanning
		// pages (bounded by MAX_HARVEST_PAGES) until the per-run quota, the tenant cap, or
		// episode exhaustion — a first page of duplicates no longer starves later episodes.
		const pageSize = Math.max(1, Math.floor(options?.limit ?? 100));
		let cursor: EpisodeCursor | undefined;
		let pages = 0;
		pagesLoop: while (harvested.length < this.maxPerRun && pages < MAX_HARVEST_PAGES) {
			const page = await this.loadEpisodePage(tenantId, options?.userId, pageSize, cursor);
			signal?.throwIfAborted();
			pages += 1;
			if (page.episodes.length === 0) break;
			cursor = page.nextCursor;

			for (const episode of page.episodes) {
				if (harvested.length >= this.maxPerRun) break pagesLoop;
				signal?.throwIfAborted();
				if (!qualifiesForHarvest(episode, this.minFrictionScore)) continue;

				if (existingEpisodeIds.has(episode.id)) {
					skipped.push({ episodeId: episode.id, reason: "already_harvested" });
					continue;
				}
				if (tenantStagedCount >= this.maxPerTenant) {
					skipped.push({ episodeId: episode.id, reason: "tenant_cap_reached" });
					continue;
				}

				// Reconstruct transcript slice from Pi Durable when possible, else synthesize from episode.
				// The full conversation may contain later runs after this episode, and
				// buildEvalCaseFromTranscript picks the LAST user turn — so slice to this episode's
				// own run. Identity resolution order:
				//   1. runId data: entries carrying `data.runId === episode.runId` delimit the run
				//      (user turn at/before the first such entry .. next user turn after the last).
				//   2. prompt text: exactly one matching user turn keeps the legacy slice
				//      (conversation start .. next user turn); multiple identical prompts are
				//      ambiguous, so fall back to the synthesized episode slice.
				//   3. no match / no transcript: synthesized episode slice.
				let entries: readonly TranscriptEntryView[] = [];
				if (this.getTranscript) {
					let full: readonly TranscriptEntryView[] | undefined;
					try {
						full = await this.getTranscript(episode.conversationId);
					} catch {
						full = undefined;
					}
					signal?.throwIfAborted();
					if (full) {
						const runIdOf = (e: TranscriptEntryView): string | undefined => {
							const data = e.data;
							if (typeof data !== "object" || data === null || Array.isArray(data)) return undefined;
							const runId = (data as Record<string, unknown>).runId;
							return typeof runId === "string" && runId.length > 0 ? runId : undefined;
						};
						let slice: readonly TranscriptEntryView[] | undefined;
						if (episode.runId) {
							let firstRunIdx = -1;
							let lastRunIdx = -1;
							for (let i = 0; i < full.length; i++) {
								if (runIdOf(full[i]!) === episode.runId) {
									if (firstRunIdx < 0) firstRunIdx = i;
									lastRunIdx = i;
								}
							}
							if (firstRunIdx >= 0) {
								let start = -1;
								for (let i = firstRunIdx; i >= 0; i--) {
									if (full[i]!.role === "user") {
										start = i;
										break;
									}
								}
								if (start >= 0) {
									let end = full.length;
									for (let i = lastRunIdx + 1; i < full.length; i++) {
										if (full[i]!.role === "user") {
											end = i;
											break;
										}
									}
									slice = full.slice(start, end);
								}
							}
						}
						if (!slice) {
							const episodePrompt = scrubText(episode.userMessage);
							const matches: number[] = [];
							for (let i = 0; i < full.length; i++) {
								const e = full[i]!;
								if (e.role === "user" && e.text !== undefined && scrubText(e.text) === episodePrompt) {
									matches.push(i);
								}
							}
							if (matches.length === 1) {
								const matchIdx = matches[0]!;
								let end = full.length;
								for (let i = matchIdx + 1; i < full.length; i++) {
									if (full[i]!.role === "user") {
										end = i;
										break;
									}
								}
								slice = full.slice(0, end);
							}
							// matches.length > 1: ambiguous prompt identity — synthesize below.
						}
						if (slice && slice.length > 0) entries = slice;
					}
				}
				signal?.throwIfAborted();
				if (entries.length === 0) {
					entries = synthesizeTranscriptFromEpisode(episode);
				}

				// Scrub every entry with BOTH redactSecrets() and redactForEval()
				const scrubbedEntries: TranscriptEntryView[] = entries.map((e) =>
					e.text !== undefined ? { ...e, text: scrubText(e.text) } : e,
				);

				// Security gate: reject prompt-injection attempts inside harvested user messages before staging
				const userTexts = scrubbedEntries
					.filter((e) => e.role === "user" && e.text)
					.map((e) => e.text!);
				const injectionHit = userTexts.find((t) => sanitizeMemoryText(t, { maxChars: 2000 }).flagged);
				if (injectionHit || sanitizeMemoryText(episode.userMessage, { maxChars: 2000 }).flagged) {
					skipped.push({ episodeId: episode.id, reason: "prompt_injection_flagged" });
					continue;
				}

				let built: EvalCase;
				const hashSource = scrubText(episode.userMessage);
				const promptHash = normalizePromptHash(hashSource);
				if (existingHashes.has(promptHash)) {
					skipped.push({ episodeId: episode.id, reason: "duplicate_prompt" });
					continue;
				}

				const frictionKinds = Array.from(new Set(episode.frictionSignals.map((s) => s.kind)));
				// Include a tenant hash in the ID: dedup is per-tenant, so equal prompts from
				// different tenants must stage to different files instead of overwriting each other.
				const tenantHash = crypto.createHash("sha256").update(episode.tenantId).digest("hex").slice(0, 8);
				const caseId = `harvest_${tenantHash}_${promptHash.slice(0, 12)}`;
				try {
					built = buildEvalCaseFromTranscript(scrubbedEntries, {
						id: caseId,
						name: `Harvested friction (${frictionKinds.join(", ") || `score=${episode.frictionScore}`})`,
						split: "evolve",
						tenant: {
							tenantId: episode.tenantId,
							userId: episode.userId,
							permissions: [...BASELINE_PERMISSIONS],
						},
					});
				} catch {
					skipped.push({ episodeId: episode.id, reason: "unbuildable_transcript" });
					continue;
				}

				// Double-check final built evalPrompt hash & injection safety
				const finalHash = normalizePromptHash(built.evalPrompt);
				if (existingHashes.has(finalHash)) {
					skipped.push({ episodeId: episode.id, reason: "duplicate_prompt" });
					continue;
				}
				if (sanitizeMemoryText(built.evalPrompt, { maxChars: 2000 }).flagged) {
					skipped.push({ episodeId: episode.id, reason: "prompt_injection_flagged" });
					continue;
				}

				const evalCase: EvalCase = {
					...built,
					split: "evolve", // Strictly evolve-only; held_out promotion requires explicit operator action
					rubric: `Resolve the user's request cleanly without triggering: ${frictionKinds.join(", ") || "tool errors or user corrections"}.`,
				};
				const meta: StagedEvalMetadata = {
					harvestedAt: this.now(),
					episodeId: episode.id,
					conversationId: episode.conversationId,
					runId: episode.runId,
					tenantId: episode.tenantId,
					promptHash: finalHash,
					frictionScore: episode.frictionScore,
					frictionKinds,
					source: "friction-harvester",
				};

				const filePath = resolveSafeStagedPath(this.evalsDir, evalCase.id);
				signal?.throwIfAborted();
				// Synchronous re-check immediately before writing closes the same-process race
				// where a concurrent harvest staged cases after our initial snapshot.
				// NOTE: cross-process races remain possible (two processes can both pass) —
				// the per-tenant cap is therefore best-effort across processes; atomic rename
				// still prevents torn files and the filename-exists check prevents overwrites.
				const freshStaged = listStagedEvals(this.evalsDir, tenantId);
				tenantStagedCount = freshStaged.length;
				if (tenantStagedCount >= this.maxPerTenant || fs.existsSync(filePath)) {
					skipped.push({ episodeId: episode.id, reason: "concurrent_cap_or_duplicate" });
					continue;
				}
				writeJsonAtomic(filePath, { evalCase, meta });

				existingHashes.add(promptHash);
				existingHashes.add(finalHash);
				existingEpisodeIds.add(episode.id);
				tenantStagedCount += 1;

				harvested.push({ id: evalCase.id, filePath, evalCase, meta });
			}
			if (!cursor || tenantStagedCount >= this.maxPerTenant) break;
		}

		return { harvested, skipped };
	}
}
