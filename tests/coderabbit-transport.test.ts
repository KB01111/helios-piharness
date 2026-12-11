import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { runCli } from "../src/cli.js";
import { loadConfig } from "../src/config.js";
import type { AppCapabilities, TelemetryStore, ToolInvocationMetric } from "../src/contracts/app-capabilities.js";
import { bootstrapHarness, DEFAULT_PERMISSIONS, type TenantContext } from "../src/index.js";
import { createGuardShapingExtension } from "../src/extensions/guard-shaping.ext.js";
import { loadSkillCatalog } from "../src/extensions/skills-loader.ext.js";
import {
	filterSkillCatalogByTags,
	normalizeSkillTags,
	refreshFrozenSkillsIndex,
} from "../src/harness/app-documents.js";
import { AppDatabase } from "../src/memory/db.js";
import { SqliteTelemetryStore } from "../src/memory/sqlite-memory.js";
import { hashToolArgs, ToolIdempotencyLedger } from "../src/security/tool-idempotency.js";

const TENANT: TenantContext = {
	tenantId: "tenant-cr",
	userId: "user-cr",
	permissions: [...DEFAULT_PERMISSIONS],
};

function writeSkill(
	skillsDir: string,
	dirName: string,
	name: string,
	options?: { readonly status?: string; readonly tags?: string },
): void {
	fs.mkdirSync(path.join(skillsDir, dirName), { recursive: true });
	const statusLine = options?.status ? `status: ${options.status}\n` : "";
	const tagsLine = options?.tags ? `tags: [${options.tags}]\n` : "";
	fs.writeFileSync(
		path.join(skillsDir, dirName, "SKILL.md"),
		`---\nname: ${name}\ndescription: ${name} description\n${statusLine}${tagsLine}---\n# ${name}\nBody of ${name}.\n`,
	);
}

describe("CodeRabbit transport/misc fixes", () => {
	const tempDirs: string[] = [];

	afterEach(() => {
		for (const dir of tempDirs.splice(0)) {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	it("bounds IMPROVEMENT_SCHEDULER_INTERVAL_MS to the Node timer ceiling while keeping 0 = disabled", () => {
		expect(loadConfig({}).improvementSchedulerIntervalMs).toBe(600_000);
		expect(loadConfig({ IMPROVEMENT_SCHEDULER_INTERVAL_MS: "2592000000" }).improvementSchedulerIntervalMs).toBe(
			600_000,
		);
		expect(loadConfig({ IMPROVEMENT_SCHEDULER_INTERVAL_MS: "2147483648" }).improvementSchedulerIntervalMs).toBe(
			600_000,
		);
		expect(loadConfig({ IMPROVEMENT_SCHEDULER_INTERVAL_MS: "2147483647" }).improvementSchedulerIntervalMs).toBe(
			2147483647,
		);
		expect(loadConfig({ IMPROVEMENT_SCHEDULER_INTERVAL_MS: "0" }).improvementSchedulerIntervalMs).toBe(0);
	});

	it("skills gate appears in help and requires a skill name", async () => {
		let out = "";
		const io = {
			stdout: (t: string) => {
				out += t;
			},
			stderr: () => undefined,
			env: {},
		};
		expect(await runCli(["--help"], io)).toBe(0);
		expect(out).toContain("skills gate <name>");

		let err = "";
		const code = await runCli(["skills", "gate"], {
			stdout: () => undefined,
			stderr: (t: string) => {
				err += t;
			},
			env: {},
		});
		expect(code).toBe(1);
		expect(err).toContain("Usage: skills gate <name>");
	});

	it("excludes skills whose frontmatter status carries a trailing comment, admits approved/unmarked", () => {
		const skillsDir = fs.mkdtempSync(path.join(os.tmpdir(), "helios-cr-skills-"));
		tempDirs.push(skillsDir);
		writeSkill(skillsDir, "draft-skill", "draft-skill", { status: "proposed # draft" });
		writeSkill(skillsDir, "plain-draft", "plain-draft", { status: "proposed" });
		writeSkill(skillsDir, "live-skill", "live-skill", { status: "approved # ok" });
		writeSkill(skillsDir, "unmarked-skill", "unmarked-skill");

		const names = loadSkillCatalog(skillsDir, []).map((s) => s.name);
		expect(names).not.toContain("draft-skill");
		expect(names).not.toContain("plain-draft");
		expect(names).toContain("live-skill");
		expect(names).toContain("unmarked-skill");
	});

	it("treats a defined skillTags filter (including []) as a filter, normalized, in refreshFrozenSkillsIndex", async () => {
		const skillsDir = fs.mkdtempSync(path.join(os.tmpdir(), "helios-cr-tags-"));
		tempDirs.push(skillsDir);
		writeSkill(skillsDir, "ops-skill", "ops-skill", { tags: "ops" });
		writeSkill(skillsDir, "other-skill", "other-skill", { tags: "misc" });

		const telemetry = { listDisabledSkills: async () => [] as string[] };

		const emptyPatch = await refreshFrozenSkillsIndex(telemetry, skillsDir, TENANT.tenantId, {
			frozenSkillsIndex: "stale",
		}, { skillTags: [] });
		expect(emptyPatch).toEqual({ changed: true, frozenSkillsIndex: "" });

		const opsPatch = await refreshFrozenSkillsIndex(telemetry, skillsDir, TENANT.tenantId, {
			frozenSkillsIndex: "stale",
		}, { skillTags: [" ops "] });
		expect(opsPatch.frozenSkillsIndex).toContain("ops-skill");
		expect(opsPatch.frozenSkillsIndex).not.toContain("other-skill");

		const allPatch = await refreshFrozenSkillsIndex(telemetry, skillsDir, TENANT.tenantId, {
			frozenSkillsIndex: "stale",
		});
		expect(allPatch.frozenSkillsIndex).toContain("ops-skill");
		expect(allPatch.frozenSkillsIndex).toContain("other-skill");

		expect(normalizeSkillTags([" Ops ", "", "DEVOPS "])).toEqual(["ops", "devops"]);
		expect(filterSkillCatalogByTags([{ tags: ["Ops"] }], [])).toEqual([]);
		expect(filterSkillCatalogByTags([{ tags: ["Ops"] }], undefined)).toEqual([{ tags: ["Ops"] }]);
	});

	// ── Guard-shaping: claimed-key handshake + artifact offload failure ──────────────────────────

	function guardHarness(options?: {
		readonly artifactsPut?: (content: string) => Promise<never>;
		readonly ttlMs?: number;
	}) {
		let nowMs = 1_700_000_000_000;
		const appDb = AppDatabase.open({ dbPath: ":memory:" });
		const ledger = new ToolIdempotencyLedger(appDb.db, { now: () => nowMs, ttlMs: options?.ttlMs ?? 24 * 60 * 60 * 1000 });
		const capabilities = {
			artifacts: {
				put: options?.artifactsPut ?? (async () => {
					throw new Error("no artifact store in this test");
				}),
				get: async () => undefined,
				delete: async () => false,
			},
			maxToolOutputBytes: 1024,
		} as unknown as AppCapabilities;
		const extension = createGuardShapingExtension({
			capabilities,
			maxToolOutputBytes: 1024,
			idempotencyLedger: ledger,
			isUnsafeReplayTool: (toolName) => toolName === "memory_pin",
		});
		const handlers = (
			extension as unknown as {
				hooks: Array<{
					handlers: {
						beforeTool: (call: unknown, api: unknown, context: unknown) => Promise<unknown>;
						afterTool: (call: unknown, result: unknown, api: unknown, context: unknown) => Promise<unknown>;
					};
				}>;
			}
		).hooks[0]!.handlers;

		const meta = {
			tenant: {
				tenantId: TENANT.tenantId,
				userId: TENANT.userId,
				permissions: [...TENANT.permissions],
				workspaceId: null,
				metadata: null,
			},
			createdAt: 0,
			frozenCoreMemory: "",
			frozenCoreMemoryAt: 0,
			frozenSkillsIndex: "",
			enabledToolPacks: [],
			forkedFrom: null,
		};
		const api = {
			conversationId: 42,
			taskId: 7,
			now: () => nowMs,
			snapshot: async (doc: { definition: { kind: string } }) =>
				doc.definition.kind === "app.conversation-meta"
					? meta
					: doc.definition.kind === "app.conversation-mode"
						? { mode: "execute", updatedAt: 0 }
						: undefined,
			memo: async (_key: string, fallback: string) => fallback,
			readSignal: async () => undefined,
		};
		return {
			appDb,
			ledger,
			handlers,
			api,
			context: {},
			setNow: (value: number) => {
				nowMs = value;
			},
			getNow: () => nowMs,
		};
	}

	it("commits under the beforeTool claimed key when afterTool args differ (coerced vs original), and serves replay from the stash past expiry", async () => {
		const h = guardHarness({ ttlMs: 1_000 });
		try {
			// beforeTool sees coerced args (optional `kind` omitted); afterTool sees the original
			// model-issued call (explicit `kind: null`) — the recomputed hash would differ.
			const coercedCall = {
				id: "call_handshake_1",
				name: "memory_pin",
				arguments: { key: "user.handshake", content: "handshake fact" },
			};
			const originalCall = {
				id: "call_handshake_1",
				name: "memory_pin",
				arguments: { key: "user.handshake", content: "handshake fact", kind: null },
			};

			expect(await h.handlers.beforeTool(coercedCall, h.api, h.context)).toBeUndefined();
			await h.handlers.afterTool(
				originalCall,
				{
					output: [{ type: "text", text: "Pinned memory [mem_1] preference user.handshake: handshake fact" }],
					details: { memoryId: "mem_1" },
				},
				h.api,
				h.context,
			);

			const claimedKey = {
				tenantId: TENANT.tenantId,
				conversationId: "42",
				callId: "call_handshake_1",
				toolName: "memory_pin",
				argsHash: hashToolArgs(coercedCall.arguments),
			};
			const originalKey = { ...claimedKey, argsHash: hashToolArgs(originalCall.arguments) };
			expect(claimedKey.argsHash).not.toBe(originalKey.argsHash);
			expect(h.ledger.get(claimedKey)?.status).toBe("committed");
			expect(h.ledger.get(originalKey)).toBeUndefined();

			// Replay: beforeTool hits committed and stashes the result; the ledger entry then
			// expires before afterTool runs — the stashed result must still be served.
			const blocked = (await h.handlers.beforeTool(coercedCall, h.api, h.context)) as { block?: string };
			expect(blocked.block).toContain("__HELIOS_IDEMPOTENT_REPLAY_HIT__");
			h.setNow(h.getNow() + 60_000); // past the 1s TTL

			const replayed = (await h.handlers.afterTool(
				originalCall,
				{
					isError: true,
					output: [],
					diagnostics: [
						{
							severity: "error",
							code: "blocked",
							message: `Tool call blocked: ${blocked.block}`,
						},
					],
				},
				h.api,
				h.context,
			)) as {
				output?: Array<{ type: string; text?: string }>;
				diagnostics?: Array<{ code?: string }>;
				isError?: boolean;
			};
			expect(replayed).toBeDefined();
			expect(replayed.isError).toBe(false);
			expect(replayed.output?.[0]?.text).toContain("Pinned memory");
			expect(replayed.diagnostics?.some((d) => d.code === "idempotent_replay_hit")).toBe(true);
		} finally {
			h.appDb.close();
		}
	});

	it("returns a bounded fallback with artifact_offload_failed and commits it when artifacts.put throws", async () => {
		const h = guardHarness({
			artifactsPut: async () => {
				throw new Error("disk full");
			},
		});
		try {
			const coercedCall = {
				id: "call_offload_fail_1",
				name: "memory_pin",
				arguments: { key: "user.big", content: "big fact" },
			};
			const originalCall = {
				id: "call_offload_fail_1",
				name: "memory_pin",
				arguments: { key: "user.big", content: "big fact", kind: null },
			};
			expect(await h.handlers.beforeTool(coercedCall, h.api, h.context)).toBeUndefined();

			const returned = (await h.handlers.afterTool(
				originalCall,
				{ output: [{ type: "text", text: "y".repeat(4000) }] },
				h.api,
				h.context,
			)) as {
				output?: Array<{ type: string; text?: string }>;
				details?: Record<string, unknown>;
				diagnostics?: Array<{ code?: string }>;
				isError?: boolean;
			};

			expect(returned).toBeDefined();
			expect(returned.isError).not.toBe(true);
			const text = returned.output?.[0]?.text ?? "";
			expect(text.length).toBeLessThan(2048);
			expect(text).toContain("Artifact offload failed");
			expect(returned.diagnostics?.some((d) => d.code === "artifact_offload_failed")).toBe(true);
			expect(returned.details?.artifactOffloadFailed).toBe(true);
			expect(returned.details?.offloadedArtifactId).toBeUndefined();

			const committed = h.ledger.get({
				tenantId: TENANT.tenantId,
				conversationId: "42",
				callId: "call_offload_fail_1",
				toolName: "memory_pin",
				argsHash: hashToolArgs(coercedCall.arguments),
			});
			expect(committed?.status).toBe("committed");
			expect(JSON.stringify(committed?.result ?? {})).toContain("artifact_offload_failed");
		} finally {
			h.appDb.close();
		}
	});

	// ── Capture telemetry legacy skill attribution ───────────────────────────────────────────────

	it("includes skillName on recordToolInvocation for skill_read when the telemetry store has no recordSkillRunOutcome", async () => {
		const skillsDir = fs.mkdtempSync(path.join(os.tmpdir(), "helios-cr-legacy-"));
		tempDirs.push(skillsDir);
		writeSkill(skillsDir, "legacy-skill", "legacy-skill", { tags: "ops" });

		const wrapperDb = AppDatabase.open({ dbPath: ":memory:" });
		const delegate = new SqliteTelemetryStore(wrapperDb);
		const captured: ToolInvocationMetric[] = [];
		const telemetry: TelemetryStore = {
			recordToolInvocation: async (metric) => {
				captured.push(metric);
				await delegate.recordToolInvocation(metric);
			},
			recordRunTelemetry: (record) => delegate.recordRunTelemetry(record),
			// Deliberately no recordSkillRunOutcome: legacy stores only got skillName via tool invocations.
			listToolInvocations: (tenantId, limit) => delegate.listToolInvocations(tenantId, limit),
			getRecentToolSequences: (tenantId, userId, limit) => delegate.getRecentToolSequences(tenantId, userId, limit),
			getSkillMetrics: (tenantId, kind) => delegate.getSkillMetrics(tenantId, kind),
			listDisabledSkills: (tenantId) => delegate.listDisabledSkills(tenantId),
			setSkillDisabled: (tenantId, skillName, disabled, reason, nowMs) =>
				delegate.setSkillDisabled(tenantId, skillName, disabled, reason, nowMs),
		};
		expect(telemetry.recordSkillRunOutcome).toBeUndefined();

		const runtime = await bootstrapHarness({
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true, skillsDir },
			capabilities: { telemetry },
			sleepCycleScheduler: false,
			improvements: false,
		});
		try {
			const conv = await runtime.harness.createConversation({ tenant: TENANT });
			runtime.testModel.enqueueMainMany([
				{
					type: "tool_calls",
					calls: [{ id: "legacy-sr-1", name: "skill_read", arguments: { name: "legacy-skill" } }],
				},
				{ type: "text", text: "Loaded the legacy skill." },
			]);
			const res = await runtime.harness.submitAndWait({
				conversationId: conv.conversationId,
				content: "Load the legacy skill please.",
			});
			expect(res.status).toBe("done");
			await runtime.harness.waitForIdle(conv.conversationId);

			const skillReadMetric = captured.find((m) => m.toolName === "skill_read");
			expect(skillReadMetric?.skillName).toBe("legacy-skill");
		} finally {
			await runtime.close();
			wrapperDb.close();
		}
	}, 30_000);

	// ── ConversationService.speculateConversation ────────────────────────────────────────────────

	it("slices the speculate delta from the fork length when forking at an earlier entry", async () => {
		const turnsByText = new Map<string, number>();
		const runtime = await bootstrapHarness({
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true },
			sleepCycleScheduler: false,
			improvements: false,
			mockMainHandler: async (req) => {
				const text = req.lastUserText ?? "";
				const n = turnsByText.get(text) ?? 0;
				turnsByText.set(text, n + 1);
				if (text.includes("BranchPrompt") && n === 0) {
					return {
						type: "tool_calls",
						calls: [{ id: "branch-search-1", name: "memory_search", arguments: { query: "branch delta" } }],
					};
				}
				if (text.includes("BranchPrompt")) return { type: "text", text: "Branch answer complete" };
				if (text.includes("SecondTurnMarker") && n < 2) {
					return {
						type: "tool_calls",
						calls: [{ id: `second-search-${n}`, name: "memory_search", arguments: { query: `second ${n}` } }],
					};
				}
				return { type: "text", text: `Echo: ${text}` };
			},
		});
		try {
			const conv = await runtime.harness.createConversation({ tenant: TENANT });
			await runtime.harness.submitAndWait({ conversationId: conv.conversationId, content: "FirstTurnPrompt" });
			const firstTranscript = await runtime.harness.getTranscript(conv.conversationId);
			const forkEntryId = firstTranscript.find((e) => e.role === "assistant")!.id;

			// Head turn after the fork point: two tool rounds, so the base transcript is much
			// longer than the forked branch will be — slicing by base length would miss the tool.
			await runtime.harness.submitAndWait({
				conversationId: conv.conversationId,
				content: "SecondTurnMarker please",
			});

			const spec = await runtime.harness.speculateConversation(conv.conversationId, {
				tenant: TENANT,
				atEntryId: forkEntryId,
				concurrency: 1,
				candidates: [{ id: "branch-only", prompt: "BranchPrompt please" }],
			});

			expect(spec.branches).toHaveLength(1);
			expect(spec.branches[0]!.toolCalls).toEqual(["memory_search"]);
			expect(spec.winner?.candidateId).toBe("branch-only");
			expect(spec.winner?.submission.answerText).toContain("Branch answer complete");
		} finally {
			await runtime.close();
		}
	}, 30_000);

	it("rejects duplicate effective speculate candidate IDs up front", async () => {
		const runtime = await bootstrapHarness({
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true },
			sleepCycleScheduler: false,
			improvements: false,
		});
		try {
			const conv = await runtime.harness.createConversation({ tenant: TENANT });
			await expect(
				runtime.harness.speculateConversation(conv.conversationId, {
					candidates: [
						{ id: "dup", prompt: "one" },
						{ id: " dup ", prompt: "two" },
					],
				}),
			).rejects.toThrow(/Duplicate candidate id "dup"/);

			await expect(
				runtime.harness.speculateConversation(conv.conversationId, {
					candidates: [{ prompt: "one" }, { id: "cand_1", prompt: "two" }],
				}),
			).rejects.toThrow(/Duplicate candidate id "cand_1"/);
		} finally {
			await runtime.close();
		}
	}, 30_000);

	it("does not mark a branch verifierPassed when the verifier failed open", async () => {
		const runtime = await bootstrapHarness({
			config: {
				piDbPath: ":memory:",
				appDbPath: ":memory:",
				useMockModels: true,
				verifierEnabled: true,
				fastModelMaxRetries: 0,
			},
			sleepCycleScheduler: false,
			improvements: false,
			mockMainHandler: async (req) => {
				const text = req.lastUserText ?? "";
				if (text.includes("BranchPrompt")) return { type: "text", text: "V".repeat(800) };
				return { type: "text", text: "short" };
			},
		});
		try {
			runtime.testModel.setDefaultFastHandler(() => ({
				type: "error",
				errorMessage: "verifier judge unavailable",
			}));
			const conv = await runtime.harness.createConversation({ tenant: TENANT });
			await runtime.harness.submitAndWait({ conversationId: conv.conversationId, content: "hi" });

			const spec = await runtime.harness.speculateConversation(conv.conversationId, {
				tenant: TENANT,
				concurrency: 1,
				candidates: [{ id: "branch-v", prompt: "BranchPrompt please" }],
			});

			const branch = spec.branches[0]!;
			// Fail-open: the answer stands (done) but it was never actually verified.
			expect(branch.submission.status).toBe("done");
			expect(branch.verifierRevisions).toBe(0);
			expect(branch.verifierPassed).toBe(false);
		} finally {
			await runtime.close();
		}
	}, 30_000);
});
