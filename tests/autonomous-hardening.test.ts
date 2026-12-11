import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
	AppDatabase,
	bootstrapHarness,
	DEFAULT_PERMISSIONS,
	hashToolArgs,
	RetentionService,
	ToolIdempotencyLedger,
	type TenantContext,
} from "../src/index.js";

const TENANT: TenantContext = {
	tenantId: "tenant-ws2",
	userId: "user-ws2",
	permissions: [...DEFAULT_PERMISSIONS],
};

describe("Workstream 2: Tool idempotency guard, frozenSkillsIndex refresh, and speculative branch-and-verify", () => {
	const tempDirs: string[] = [];

	afterEach(() => {
		for (const dir of tempDirs.splice(0)) {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	it("short-circuits committed replay of an unsafe mutating tool with idempotent_replay_hit and blocks in_flight crash replays without double side effects", async () => {
		const runtime = await bootstrapHarness({
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true },
			sleepCycleScheduler: false,
			improvements: false,
		});
		try {
			const conv = await runtime.harness.createConversation({ tenant: TENANT });
			const pinArgs = { key: "user.idempotent.test", content: "only execute once", kind: "preference" };

			// 1. First execution commits into tool_idempotency_ledger
			runtime.testModel.enqueueMainMany([
				{
					type: "tool_calls",
					calls: [{ id: "call_idem_1", name: "memory_pin", arguments: pinArgs }],
				},
				{ type: "text", text: "Pinned once." },
			]);
			const r1 = await runtime.harness.submitAndWait({
				conversationId: conv.conversationId,
				content: "Pin my preference.",
			});
			expect(r1.status).toBe("done");

			const key = {
				tenantId: TENANT.tenantId,
				conversationId: conv.conversationId,
				callId: "call_idem_1",
				toolName: "memory_pin",
				argsHash: hashToolArgs(pinArgs),
			};
			const ledgerRec = runtime.toolIdempotencyLedger.get(key);
			expect(ledgerRec?.status).toBe("committed");

			// Spy on memory.pinMemory by tracking current count; replay the exact same (callId, toolName, args)
			const beforeCount = (await runtime.capabilities.memory.listMemories(TENANT.tenantId, TENANT.userId)).length;
			expect(beforeCount).toBe(1);

			// Delete the memory out-of-band so if memory_pin actually re-executed, it would recreate it!
			const mems = await runtime.capabilities.memory.listMemories(TENANT.tenantId, TENANT.userId);
			await runtime.capabilities.memory.forgetMemory(TENANT.tenantId, TENANT.userId, mems[0]!.id);
			expect((await runtime.capabilities.memory.listMemories(TENANT.tenantId, TENANT.userId)).length).toBe(0);

			// Replay with identical callId + toolName + args -> must return cached result with idempotent_replay_hit and NOT execute side effect
			runtime.testModel.enqueueMainMany([
				{
					type: "tool_calls",
					calls: [{ id: "call_idem_1", name: "memory_pin", arguments: pinArgs }],
				},
				{ type: "text", text: "Replayed safely from cache." },
			]);
			const r2 = await runtime.harness.submitAndWait({
				conversationId: conv.conversationId,
				content: "Replay the same call.",
			});
			expect(r2.status).toBe("done");
			// Side effect was NOT re-executed (memory remains deleted)
			expect((await runtime.capabilities.memory.listMemories(TENANT.tenantId, TENANT.userId)).length).toBe(0);

			const transcript = await runtime.harness.getTranscript(conv.conversationId);
			const replayEntries = transcript.filter((e) => e.role === "toolResult" && e.toolCallId === "call_idem_1");
			expect(replayEntries).toHaveLength(2);
			const secondResult = replayEntries[1]!;
			expect(secondResult.isError).toBe(false);
			expect(secondResult.text).toContain("Pinned memory");
			const diags = (secondResult.data as { diagnostics?: Array<{ code?: string }> } | undefined)?.diagnostics ?? [];
			expect(diags.some((d) => d.code === "idempotent_replay_hit")).toBe(true);

			// 2. Simulate an in_flight entry left behind by a crashed worker: must BLOCK instead of double-executing
			const crashArgs = { key: "user.crashed.pin", content: "do not double execute", kind: "fact" };
			runtime.toolIdempotencyLedger.claim({
				tenantId: TENANT.tenantId,
				conversationId: conv.conversationId,
				callId: "call_crash_inflight",
				toolName: "memory_pin",
				argsHash: hashToolArgs(crashArgs),
			});
			runtime.testModel.enqueueMainMany([
				{
					type: "tool_calls",
					calls: [{ id: "call_crash_inflight", name: "memory_pin", arguments: crashArgs }],
				},
				{ type: "text", text: "Blocked crashed in-flight retry." },
			]);
			const r3 = await runtime.harness.submitAndWait({
				conversationId: conv.conversationId,
				content: "Retry crashed call.",
			});
			expect(r3.status).toBe("done");
			expect((await runtime.capabilities.memory.listMemories(TENANT.tenantId, TENANT.userId)).length).toBe(0);

			const afterCrashTranscript = await runtime.harness.getTranscript(conv.conversationId);
			const blockedEntry = afterCrashTranscript.find((e) => e.role === "toolResult" && e.toolCallId === "call_crash_inflight");
			expect(blockedEntry?.isError).toBe(true);
			expect(blockedEntry?.text).toContain("already in_flight");
		} finally {
			await runtime.close();
		}
	});

	it("prunes expired tool_idempotency_ledger entries via RetentionService", async () => {
		let nowMs = Date.UTC(2026, 10, 1);
		const appDb = AppDatabase.open({ dbPath: ":memory:" });
		try {
			const ledger = new ToolIdempotencyLedger(appDb.db, { now: () => nowMs, ttlMs: 1_000 });
			ledger.claim({
				tenantId: "t1",
				conversationId: "c1",
				callId: "k1",
				toolName: "memory_pin",
				argsHash: "h1",
			});
			nowMs += 5_000; // past expiry
			const retention = new RetentionService({ appDb, now: () => nowMs, intervalMs: 0 });
			const report = await retention.sweepOnce();
			expect(report.deleted.tool_idempotency_ledger).toBe(1);
		} finally {
			appDb.close();
		}
	});

	it("refreshes frozenSkillsIndex on conversation reset without mutating mid-session and filters disabled skills", async () => {
		const skillsDir = fs.mkdtempSync(path.join(os.tmpdir(), "helios-ws2-skills-"));
		tempDirs.push(skillsDir);

		fs.mkdirSync(path.join(skillsDir, "skill-alpha"), { recursive: true });
		fs.writeFileSync(
			path.join(skillsDir, "skill-alpha", "SKILL.md"),
			"---\nname: skill-alpha\ndescription: Alpha skill\ntags: [ops]\n---\n# Alpha\n",
		);

		const runtime = await bootstrapHarness({
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true, skillsDir },
			sleepCycleScheduler: false,
			improvements: false,
		});
		try {
			const conv = await runtime.harness.createConversation({ tenant: TENANT });
			runtime.testModel.enqueueMain({ type: "text", text: "Turn 1 OK" });
			await runtime.harness.submitAndWait({ conversationId: conv.conversationId, content: "Turn 1" });

			const firstPrompt = runtime.testModel.getRecordedRequests({ modelId: "main" })[0]!.leadingSystemPrompt;
			expect(firstPrompt).toContain("skill-alpha");
			expect(firstPrompt).not.toContain("skill-beta");

			// Add skill-beta and disable skill-alpha MID-SESSION
			fs.mkdirSync(path.join(skillsDir, "skill-beta"), { recursive: true });
			fs.writeFileSync(
				path.join(skillsDir, "skill-beta", "SKILL.md"),
				"---\nname: skill-beta\ndescription: Beta skill\ntags: [ops]\n---\n# Beta\n",
			);
			await runtime.capabilities.telemetry.setSkillDisabled(TENANT.tenantId, "skill-alpha", true, "degraded");

			// Turn 2 mid-session: KV-cache prefix MUST remain byte-identical!
			runtime.testModel.enqueueMain({ type: "text", text: "Turn 2 OK" });
			await runtime.harness.submitAndWait({ conversationId: conv.conversationId, content: "Turn 2" });
			const secondPrompt = runtime.testModel.getRecordedRequests({ modelId: "main" })[1]!.leadingSystemPrompt;
			expect(secondPrompt).toBe(firstPrompt);

			// Reset conversation -> frozenSkillsIndex refreshes: skill-beta appears and disabled skill-alpha disappears!
			await runtime.harness.resetConversation(conv.conversationId, "Fresh start");
			runtime.testModel.clearRecordedRequests();
			runtime.testModel.enqueueMain({ type: "text", text: "Turn 3 OK" });
			await runtime.harness.submitAndWait({ conversationId: conv.conversationId, content: "Turn 3" });

			const afterResetPrompt = runtime.testModel.getRecordedRequests({ modelId: "main" })[0]!.leadingSystemPrompt;
			expect(afterResetPrompt).toContain("skill-beta");
			expect(afterResetPrompt).not.toContain("skill-alpha");
		} finally {
			await runtime.close();
		}
	});

	it("runs speculative branch-and-verify forks, scores branches, tags losers, and promotes the winner", async () => {
		const runtime = await bootstrapHarness({
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true },
			sleepCycleScheduler: false,
			improvements: false,
			mockMainHandler: async (req) => {
				const text = req.lastUserText ?? "";
				if (text.includes("Approach A")) {
					return { type: "text", text: "Suboptimal draft answer" };
				}
				return { type: "text", text: "Verified optimal answer with exact details" };
			},
		});
		try {
			const conv = await runtime.harness.createConversation({ tenant: TENANT });
			await runtime.harness.submitAndWait({
				conversationId: conv.conversationId,
				content: "Establish baseline context for Helios rollout.",
			});

			const spec = await runtime.harness.speculateConversation(conv.conversationId, {
				tenant: TENANT,
				concurrency: 2,
				promoteWinner: true,
				candidates: [
					{ id: "branch-a", prompt: "Try Approach A for rollout" },
					{ id: "branch-b", prompt: "Try Approach B for rollout" },
				],
				evaluator: (outcome) =>
					outcome.submission.answerText?.includes("Verified optimal") ? 95 : 40,
			});

			expect(spec.branches).toHaveLength(2);
			expect(spec.winner?.candidateId).toBe("branch-b");
			expect(spec.winner?.promoted).toBe(true);
			expect(spec.promotedEntryId).toBeDefined();

			// Losing fork is tagged for friction mining in its ConversationMetaDoc metadata
			const loser = spec.branches.find((b) => b.candidateId === "branch-a")!;
			const loserInfo = await runtime.harness.getConversation(loser.conversationId);
			expect(loserInfo?.tenant.metadata?.speculativeOutcome).toBe("loser");
			expect(loserInfo?.tenant.metadata?.speculativeWinnerId).toBe(spec.winner?.conversationId);

			// Base conversation now contains the promoted winning answer
			const baseTranscript = await runtime.harness.getTranscript(conv.conversationId);
			expect(baseTranscript.some((e) => e.role === "assistant" && e.text?.includes("Verified optimal"))).toBe(true);
		} finally {
			await runtime.close();
		}
	});
});
