import { contentText, type AssistantMessage, type ToolCall, type ToolResultMessage } from "@earendil-works/pi-ai";
import {
	AssistantEntry,
	defineExtension,
	defineTask,
	GenerationTask,
	hook,
	hookTask,
	ResetEntry,
	ToolResultEntry,
	ToolTask,
	UserEntry,
	type EntryId,
	type EntryRecord,
	type Extension,
} from "@earendil-works/pi-durable";
import type { AppCapabilities, FrictionSignalKind, ToolTraceItem } from "../contracts/app-capabilities.js";
import { ConversationMetaDoc, RunTelemetryDoc, VerifierDoc } from "../harness/app-documents.js";
import { detectFrictionSignals, type FrictionAnalysisResult } from "../memory/friction-signals.js";

export type CaptureEpisodeInput = {
	readonly first: EntryId;
	readonly answer: EntryId;
	readonly last: EntryId;
	readonly reason: "answer" | "terminate";
};

/** Earlier user turns fed to the friction detector (repeat/rephrase detection). */
const PREVIOUS_USER_MESSAGES = 8;
const PREVIOUS_USER_PAGE_SIZE = 24;
const PREVIOUS_USER_MAX_PAGES = 5;

/** Friction score threshold at/above which active skills in a run are attributed a degraded outcome. */
const DEFAULT_SKILL_DEGRADED_FRICTION_THRESHOLD = 3;
/** Default streaming utility feedback learning rate (alpha). */
const DEFAULT_MEMORY_FEEDBACK_ALPHA = 0.25;

type CaptureEpisodeCheckpoint = {
	phase: "capture";
};

export type CaptureEpisodeResult = {
	readonly episodeId?: string;
	readonly frictionScore: number;
	readonly toolCount: number;
	readonly memoryFeedbackUpdated?: number;
	readonly attributedSkills?: readonly string[];
};

const HARD_FAILURE_SIGNALS: ReadonlySet<FrictionSignalKind> = new Set([
	"user_correction",
	"user_repetition",
	"abandoned_tool_loop",
	"verifier_revised",
	"run_terminated",
]);

const MODERATE_FRICTION_SIGNALS: ReadonlySet<FrictionSignalKind> = new Set([
	"tool_error",
	"repeated_tool_call",
	"auth_blocked",
	"high_turn_count",
]);

/**
 * Deterministic run outcome rating in [0, 1] used for streaming long-term memory utility feedback.
 * Zero LLM calls.
 */
export function computeRunOutcomeRating(friction: FrictionAnalysisResult, verifierRevised = false): number {
	if (verifierRevised) return 0.0;
	for (const signal of friction.signals) {
		if (HARD_FAILURE_SIGNALS.has(signal.kind)) return 0.0;
	}
	if (friction.score === 0) return 1.0;
	for (const signal of friction.signals) {
		if (MODERATE_FRICTION_SIGNALS.has(signal.kind)) return 0.25;
	}
	return friction.score >= 2 ? 0.25 : 0.6;
}

function isSkillRunDegraded(
	friction: FrictionAnalysisResult,
	verifierRevised: boolean,
	threshold: number = DEFAULT_SKILL_DEGRADED_FRICTION_THRESHOLD,
): { degraded: boolean; reason?: string } {
	if (verifierRevised) return { degraded: true, reason: "verifier_revised" };
	for (const signal of friction.signals) {
		if (
			signal.kind === "user_correction" ||
			signal.kind === "abandoned_tool_loop" ||
			signal.kind === "verifier_revised" ||
			signal.kind === "run_terminated"
		) {
			return { degraded: true, reason: signal.kind };
		}
	}
	if (friction.score >= threshold) {
		return { degraded: true, reason: `friction_score:${friction.score}` };
	}
	return { degraded: false };
}

function buildToolTrace(entries: readonly EntryRecord[]): ToolTraceItem[] {
	const callById = new Map<string, ToolCall>();

	for (const entry of entries) {
		if (!AssistantEntry.is(entry)) continue;
		const msg = entry.model?.[0] as AssistantMessage | undefined;
		if (!msg || msg.role !== "assistant") continue;
		for (const block of msg.content) {
			if (block.type === "toolCall") {
				callById.set(block.id, block);
			}
		}
	}

	const trace: ToolTraceItem[] = [];
	for (const entry of entries) {
		if (!ToolResultEntry.is(entry)) continue;
		const msg = entry.model?.[0] as ToolResultMessage | undefined;
		if (!msg || msg.role !== "toolResult") continue;
		const call = callById.get(msg.toolCallId);
		const diagnostics = entry.data?.diagnostics ?? [];
		const diagnosticCodes = diagnostics
			.map((d) => d.code)
			.filter((code): code is string => typeof code === "string" && code.length > 0);

		// Blocked calls have empty output; the reason lives in the diagnostic message ("Tool call blocked: ...").
		const resultText = [
			contentText(msg.content),
			...diagnostics.map((d) => (typeof d.message === "string" ? d.message : "")),
		]
			.map((part) => part.trim())
			.filter((part) => part.length > 0)
			.join("\n")
			.slice(0, 500);

		trace.push({
			callId: msg.toolCallId,
			toolName: msg.toolName,
			argumentsJson: JSON.stringify(call?.arguments ?? {}),
			isError: msg.isError,
			diagnosticCodes,
			...(resultText ? { resultText } : {}),
			...(msg.durationMs !== undefined ? { durationMs: msg.durationMs } : {}),
		});
	}

	return trace;
}

const MEMORY_ID_PATTERN = /\bmem_[A-Za-z0-9_-]{4,}\b/g;

/**
 * Extracts long-term memory IDs retrieved via `memory_search` (`details.ids`) and any
 * explicit `mem_*` IDs referenced inside the captured run slice. Excludes mid-term episode IDs (`ep_*`).
 */
function extractRetrievedMemoryIds(entries: readonly EntryRecord[]): string[] {
	const ids = new Set<string>();
	for (const entry of entries) {
		const msg = entry.model?.[0];
		if (!msg) continue;
		if (ToolResultEntry.is(entry) && msg.role === "toolResult") {
			const toolMsg = msg as ToolResultMessage;
			if (toolMsg.toolName === "memory_search" && !toolMsg.isError && toolMsg.details && typeof toolMsg.details === "object") {
				const rawIds = (toolMsg.details as { ids?: unknown }).ids;
				if (Array.isArray(rawIds)) {
					for (const id of rawIds) {
						if (typeof id === "string" && id.trim().length > 0 && !id.startsWith("ep_")) {
							ids.add(id.trim());
						}
					}
				}
			}
			const text = contentText(toolMsg.content);
			for (const match of text.matchAll(MEMORY_ID_PATTERN)) {
				ids.add(match[0]);
			}
		} else if (msg.role === "assistant") {
			const text = contentText((msg as AssistantMessage).content);
			for (const match of text.matchAll(MEMORY_ID_PATTERN)) {
				ids.add(match[0]);
			}
		}
	}
	return Array.from(ids);
}

/**
 * Extracts skill names loaded via `skill_read` in the given entries, separating
 * cleanly loaded skills from I/O-errored reads (ignoring already-disabled rejections).
 */
function extractSkillsFromEntries(entries: readonly EntryRecord[]): {
	loaded: Set<string>;
	readErrors: Set<string>;
} {
	const callNameById = new Map<string, string>();
	for (const entry of entries) {
		if (!AssistantEntry.is(entry)) continue;
		const msg = entry.model?.[0] as AssistantMessage | undefined;
		if (!msg || msg.role !== "assistant") continue;
		for (const block of msg.content) {
			if (block.type === "toolCall" && block.name === "skill_read") {
				const argName = (block.arguments as Record<string, unknown> | undefined)?.name;
				if (typeof argName === "string" && argName.trim().length > 0) {
					callNameById.set(block.id, argName.trim());
				}
			}
		}
	}

	const loaded = new Set<string>();
	const readErrors = new Set<string>();
	for (const entry of entries) {
		if (!ToolResultEntry.is(entry)) continue;
		const msg = entry.model?.[0] as ToolResultMessage | undefined;
		if (!msg || msg.role !== "toolResult" || msg.toolName !== "skill_read") continue;
		const details =
			msg.details && typeof msg.details === "object" && !Array.isArray(msg.details)
				? (msg.details as { skillName?: unknown; disabled?: unknown })
				: undefined;
		if (details?.disabled === true) continue;
		const skillName =
			(typeof details?.skillName === "string" && details.skillName.trim()) ||
			callNameById.get(msg.toolCallId);
		if (!skillName) continue;
		if (msg.isError) {
			readErrors.add(skillName);
		} else {
			loaded.add(skillName);
		}
	}
	return { loaded, readErrors };
}

/** Computes wall-clock duration in milliseconds from message timestamps in the run slice. */
function computeRunDurationMs(entries: readonly EntryRecord[]): number | undefined {
	let minTs = Number.POSITIVE_INFINITY;
	let maxEndTs = Number.NEGATIVE_INFINITY;
	for (const entry of entries) {
		const msg = entry.model?.[0];
		if (!msg || typeof msg.timestamp !== "number" || !Number.isFinite(msg.timestamp)) continue;
		if (msg.timestamp < minTs) minTs = msg.timestamp;
		const duration =
			"durationMs" in msg && typeof msg.durationMs === "number" && Number.isFinite(msg.durationMs)
				? Math.max(0, msg.durationMs)
				: 0;
		const endTs = msg.timestamp + duration;
		if (endTs > maxEndTs) maxEndTs = endTs;
	}
	if (!Number.isFinite(minTs) || !Number.isFinite(maxEndTs)) return undefined;
	return Math.max(0, maxEndTs - minTs);
}

function extractUserAndAssistantText(entries: readonly EntryRecord[], answerEntryId: EntryId): {
	userMessage: string;
	assistantSummary: string;
} {
	const userParts: string[] = [];
	let assistantSummary = "";

	for (const entry of entries) {
		const msg = entry.model?.[0];
		if (!msg) continue;
		if (UserEntry.is(entry) || msg.role === "user") {
			const text = contentText(msg.content as never).trim();
			if (text) userParts.push(text);
		}
		if (entry.id === answerEntryId && msg.role === "assistant") {
			assistantSummary = contentText(msg.content).trim().slice(0, 1200);
		}
	}

	return {
		userMessage: userParts.join("\n").slice(0, 2000),
		assistantSummary,
	};
}

/**
 * Isolated Extension (Loop 1): Passive mid-term capture, deterministic friction
 * tagging, streaming memory utility feedback, and run-level Skill Dojo outcome attribution.
 *
 * Zero LLM calls occur inside Loop 1.
 */
export function createCaptureTelemetryExtension(capabilities: AppCapabilities): Extension {
	const CaptureEpisodeTask = defineTask<CaptureEpisodeInput, CaptureEpisodeCheckpoint, CaptureEpisodeResult>({
		name: "app.capture-episode",
		version: 1,
		initial: () => ({ phase: "capture" }),
		phases: {
			capture: async (task, runtime, context) => {
				const meta = await runtime.snapshot(ConversationMetaDoc, runtime.conversationId, context);
				if (!meta) {
					await runtime.commit(
						() => ({
							status: "terminal",
							outcome: { status: "completed", result: { frictionScore: 0, toolCount: 0 } },
						}),
						context,
					);
					return;
				}

				const allEntries: EntryRecord[] = [];
				let cursor: Awaited<ReturnType<typeof runtime.entries>>["next"];
				do {
					const page = await runtime.entries(
						{
							minEntryId: task.input.first,
							maxEntryId: task.input.last,
							order: "ascending",
						},
						256,
						cursor,
						context,
					);
					allEntries.push(...page.items);
					cursor = page.next;
				} while (cursor !== undefined);

				const toolTrace = buildToolTrace(allEntries);
				const { userMessage, assistantSummary } = extractUserAndAssistantText(allEntries, task.input.answer);

				// Recent earlier user turns let the friction detector spot rephrased/repeated requests,
				// and earlier successful `skill_read` calls tell us which skills are still active in this window.
				const previousUserMessages: string[] = [];
				const windowActiveSkills = new Set<string>();
				if (Number(task.input.first) > 1) {
					// Page backwards (newest first) until enough earlier USER messages are found: a window of
					// mixed entries is mostly assistant/tool output, so one fixed-size read could find none.
					const newestFirst: string[] = [];
					let earlierCursor: Awaited<ReturnType<typeof runtime.entries>>["next"];
					let hitReset = false;
					for (let pageIndex = 0; pageIndex < PREVIOUS_USER_MAX_PAGES; pageIndex++) {
						const earlier = await runtime.entries(
							{ maxEntryId: (Number(task.input.first) - 1) as EntryId, order: "descending" },
							PREVIOUS_USER_PAGE_SIZE,
							earlierCursor,
							context,
						);
						for (const entry of earlier.items) {
							if (ResetEntry.is(entry)) {
								hitReset = true;
							}
							if (!hitReset && ToolResultEntry.is(entry)) {
								const tMsg = entry.model?.[0] as ToolResultMessage | undefined;
								if (tMsg?.role === "toolResult" && tMsg.toolName === "skill_read" && !tMsg.isError) {
									const details =
										tMsg.details && typeof tMsg.details === "object" && !Array.isArray(tMsg.details)
											? (tMsg.details as { skillName?: unknown; disabled?: unknown })
											: undefined;
									if (details?.disabled !== true && typeof details?.skillName === "string" && details.skillName.trim()) {
										windowActiveSkills.add(details.skillName.trim());
									}
								}
							}
							const msg = entry.model?.[0];
							if (msg && msg.role === "user" && newestFirst.length < PREVIOUS_USER_MESSAGES) {
								const text = contentText(msg.content as never).trim();
								if (text) newestFirst.push(text.slice(0, 500));
							}
						}
						earlierCursor = earlier.next;
						if ((newestFirst.length >= PREVIOUS_USER_MESSAGES && hitReset) || earlierCursor === undefined) break;
					}
					previousUserMessages.push(...newestFirst.reverse());
				}

				const verifierDoc = await runtime.snapshot(VerifierDoc, runtime.conversationId, context);
				const verifierRevisions =
					verifierDoc && verifierDoc.runFirst === Number(task.input.first) ? verifierDoc.revisions : 0;
				const durationMs = computeRunDurationMs(allEntries);

				const friction = detectFrictionSignals({
					userMessage,
					assistantSummary,
					toolTrace,
					previousUserMessages,
					...(durationMs !== undefined ? { durationMs } : {}),
					...(verifierRevisions > 0 ? { verifierRevisions } : {}),
					...(task.input.reason === "terminate" ? { terminated: true } : {}),
				});

				const runId = `run:${task.input.first}:${task.input.last}`;
				const timestamp = runtime.now();
				const conversationId = String(runtime.conversationId);
				const memoryUserId = meta.memoryUserId || meta.tenant.userId;

				const episode = await capabilities.memory.recordEpisode({
					tenantId: meta.tenant.tenantId,
					userId: meta.tenant.userId,
					conversationId,
					runId,
					userMessage,
					assistantSummary,
					toolTrace,
					frictionSignals: friction.signals,
					frictionScore: friction.score,
					createdAt: timestamp,
				});

				// 1. Streaming Memory Utility Feedback (idempotent per runId)
				let memoryFeedbackUpdated = 0;
				const retrievedMemoryIds = extractRetrievedMemoryIds(allEntries);
				if (retrievedMemoryIds.length > 0 && capabilities.memory.applyFeedback) {
					const rating = computeRunOutcomeRating(friction, verifierRevisions > 0);
					memoryFeedbackUpdated = await capabilities.memory.applyFeedback(
						meta.tenant.tenantId,
						memoryUserId,
						retrievedMemoryIds,
						rating,
						DEFAULT_MEMORY_FEEDBACK_ALPHA,
						{ conversationId, runId },
					);
				}

				// 2. Run-level Skill Dojo outcome attribution (distinct from raw skill_read I/O)
				const runSkills = extractSkillsFromEntries(allEntries);
				const activeSkills = new Set<string>([...windowActiveSkills, ...runSkills.loaded]);
				const attributedSkills: string[] = [];
				if (capabilities.telemetry.recordSkillRunOutcome) {
					const runDegradation = isSkillRunDegraded(friction, verifierRevisions > 0);
					for (const skillName of activeSkills) {
						await capabilities.telemetry.recordSkillRunOutcome({
							tenantId: meta.tenant.tenantId,
							conversationId,
							runId,
							skillName,
							degraded: runDegradation.degraded,
							frictionScore: friction.score,
							...(runDegradation.reason ? { reason: runDegradation.reason } : {}),
							...(durationMs !== undefined ? { durationMs } : {}),
							createdAt: timestamp,
						});
						attributedSkills.push(skillName);
					}
					for (const erroredSkill of runSkills.readErrors) {
						if (activeSkills.has(erroredSkill)) continue;
						await capabilities.telemetry.recordSkillRunOutcome({
							tenantId: meta.tenant.tenantId,
							conversationId,
							runId,
							skillName: erroredSkill,
							degraded: true,
							frictionScore: friction.score,
							reason: "skill_read_error",
							...(durationMs !== undefined ? { durationMs } : {}),
							createdAt: timestamp,
						});
						attributedSkills.push(erroredSkill);
					}
				}

				await capabilities.telemetry.recordRunTelemetry({
					tenantId: meta.tenant.tenantId,
					userId: meta.tenant.userId,
					conversationId,
					runId,
					toolNames: toolTrace.map((t) => t.toolName),
					frictionScore: friction.score,
					frictionKinds: Array.from(new Set(friction.signals.map((s) => s.kind))),
					createdAt: timestamp,
				});

				await runtime.commit(async (tx) => {
					const doc = await tx.doc(RunTelemetryDoc, runtime.conversationId);
					doc.totalRunsCaptured += 1;
					doc.lastCapturedEntryId = Math.max(doc.lastCapturedEntryId, Number(task.input.last));
					return {
						status: "terminal",
						outcome: {
							status: "completed",
							result: {
								episodeId: episode.id,
								frictionScore: friction.score,
								toolCount: toolTrace.length,
								...(memoryFeedbackUpdated > 0 ? { memoryFeedbackUpdated } : {}),
								...(attributedSkills.length > 0 ? { attributedSkills } : {}),
							},
						},
					};
				}, context);
			},
		},
		abort: async (_task, runtime, context) => {
			await runtime.commit(() => ({ status: "terminal", outcome: { status: "aborted" } }), context);
		},
	});

	return defineExtension({
		name: "capture-telemetry",
		tasks: [CaptureEpisodeTask],
		hooks: [
			hook(ToolTask, {
				afterTool: async (call, result, api, context) => {
					const meta = await api.snapshot(ConversationMetaDoc, api.conversationId, context);
					if (!meta) return undefined;

					const firstDiagCode = result.diagnostics?.find((d) => d.code !== undefined)?.code;

					// Legacy attribution for telemetry stores without the run-level recorder
					// (`recordSkillRunOutcome` absent): carry the skill name on the tool invocation
					// itself so skill health still records skill_read outcomes. When the run recorder
					// exists it owns attribution in CaptureEpisodeTask — omit skillName here to avoid
					// double-counting the same skill_read as both a tool and a run outcome.
					let legacySkillName: string | undefined;
					if (!capabilities.telemetry.recordSkillRunOutcome && call.name === "skill_read") {
						const argName = (call.arguments as Record<string, unknown> | undefined)?.name;
						if (typeof argName === "string" && argName.trim().length > 0) {
							legacySkillName = argName.trim();
						} else {
							const details =
								result.details && typeof result.details === "object" && !Array.isArray(result.details)
									? (result.details as { skillName?: unknown })
									: undefined;
							if (typeof details?.skillName === "string" && details.skillName.trim().length > 0) {
								legacySkillName = details.skillName.trim();
							}
						}
					}

					// Record tool-level telemetry only here; skill-level health is attributed per run
					// inside CaptureEpisodeTask so Skill Dojo measures run outcomes rather than raw skill_read I/O.
					await capabilities.telemetry.recordToolInvocation({
						tenantId: meta.tenant.tenantId,
						userId: meta.tenant.userId,
						conversationId: String(api.conversationId),
						callId: call.id,
						toolName: call.name,
						...(legacySkillName ? { skillName: legacySkillName } : {}),
						isError: result.isError === true,
						...(firstDiagCode ? { diagnosticCode: firstDiagCode } : {}),
						createdAt: api.now(),
					});

					return undefined;
				},
			}),
			hook(GenerationTask, {
				afterRun: async (run) => {
					return {
						tasks: [
							hookTask(CaptureEpisodeTask, {
								first: run.first,
								answer: run.answer,
								last: run.last,
								reason: run.reason,
							}),
						],
					};
				},
			}),
		],
	});
}
