import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
	bootstrapHarness,
	computeRunOutcomeRating,
	DEFAULT_PERMISSIONS,
	detectFrictionSignals,
	SkillDojo,
	type TenantContext,
} from "../src/index.js";

const TENANT: TenantContext = {
	tenantId: "tenant-ws1",
	userId: "user-ws1",
	permissions: [...DEFAULT_PERMISSIONS],
};

describe("Workstream 1: Loop 1 telemetry, streaming memory utility feedback, and run-level skill attribution", () => {
	const tempDirs: string[] = [];

	afterEach(() => {
		for (const dir of tempDirs.splice(0)) {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	it("updates long-term memory feedback_weight up on clean runs, down on user_correction / verifier revision, and is idempotent on replay", async () => {
		const runtime = await bootstrapHarness({
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true, verifierEnabled: true },
			sleepCycleScheduler: false,
			improvements: false,
		});
		try {
			const pinned = await runtime.capabilities.memory.pinMemory(TENANT.tenantId, TENANT.userId, {
				key: "user.deploy.tool",
				content: "Always deploy using pnpm build and docker compose",
				kind: "procedure",
			});
			const initial = await runtime.capabilities.memory.getMemoryById(TENANT.tenantId, TENANT.userId, pinned.id);
			expect(initial?.feedbackWeight).toBeCloseTo(0.5, 5);

			const conv = await runtime.harness.createConversation({ tenant: TENANT });

			// Clean run: calls memory_search (which returns pinned.id), verifier passes -> rating = 1.0
			runtime.testModel.enqueueMainMany([
				{
					type: "tool_calls",
					calls: [{ id: "ms-1", name: "memory_search", arguments: { query: "deploy pnpm" } }],
				},
				{ type: "text", text: "Deploying with pnpm build and docker compose." },
			]);
			runtime.testModel.enqueueFastJson({ verdict: "pass", issues: [] });

			const cleanRes = await runtime.harness.submitAndWait({
				conversationId: conv.conversationId,
				content: "How should we deploy this service?",
			});
			expect(cleanRes.status).toBe("done");
			await runtime.harness.waitForIdle(conv.conversationId);

			const afterClean = await runtime.capabilities.memory.getMemoryById(TENANT.tenantId, TENANT.userId, pinned.id);
			// w' = 0.5 + 0.25 * (1.0 - 0.5) = 0.625
			expect(afterClean?.feedbackWeight).toBeGreaterThan(0.6);
			expect(afterClean?.feedbackWeight).toBeCloseTo(0.625, 4);

			// Run with user_correction AND verifier revision -> rating = 0.0
			runtime.testModel.enqueueMainMany([
				{
					type: "tool_calls",
					calls: [{ id: "ms-2", name: "memory_search", arguments: { query: "deploy pnpm" } }],
				},
				{ type: "text", text: "Initial flawed deployment instructions." },
				{ type: "text", text: "Revised deployment instructions after verifier check." },
			]);
			runtime.testModel.enqueueFastJson({ verdict: "revise", issues: ["Answer omitted docker compose step."] });
			runtime.testModel.enqueueFastJson({ verdict: "pass", issues: [] });

			const badRes = await runtime.harness.submitAndWait({
				conversationId: conv.conversationId,
				content: "No, actually that's wrong — fix the deploy guide.",
			});
			expect(badRes.status).toBe("done");
			await runtime.harness.waitForIdle(conv.conversationId);

			const afterBad = await runtime.capabilities.memory.getMemoryById(TENANT.tenantId, TENANT.userId, pinned.id);
			// w' = 0.625 + 0.25 * (0.0 - 0.625) = 0.46875
			expect(afterBad?.feedbackWeight).toBeLessThan(afterClean!.feedbackWeight!);
			expect(afterBad?.feedbackWeight).toBeCloseTo(0.46875, 4);

			// Verify episode captured verifier_revised friction signal deterministically
			const episodes = await runtime.capabilities.memory.listEpisodes(TENANT.tenantId, TENANT.userId);
			const badEpisode = episodes.find((e) => e.userMessage.includes("fix the deploy guide"));
			expect(badEpisode).toBeDefined();
			expect(badEpisode!.frictionSignals.some((s) => s.kind === "verifier_revised")).toBe(true);
			expect(badEpisode!.frictionSignals.some((s) => s.kind === "user_correction")).toBe(true);

			// Replaying applyFeedback with the exact same runId must be an idempotent no-op
			const updated = await runtime.capabilities.memory.applyFeedback!(
				TENANT.tenantId,
				TENANT.userId,
				[pinned.id],
				0.0,
				0.25,
				{ conversationId: conv.conversationId, runId: badEpisode!.runId },
			);
			expect(updated).toBe(0);
			const afterReplay = await runtime.capabilities.memory.getMemoryById(TENANT.tenantId, TENANT.userId, pinned.id);
			expect(afterReplay?.feedbackWeight).toBeCloseTo(afterBad!.feedbackWeight!, 6);
		} finally {
			await runtime.close();
		}
	});

	it("attributes run-level skill outcomes so Skill Dojo disables a skill that loads cleanly via skill_read but causes high friction, and emits SimLog entries", async () => {
		const skillsDir = fs.mkdtempSync(path.join(os.tmpdir(), "helios-ws1-skills-"));
		tempDirs.push(skillsDir);
		fs.mkdirSync(path.join(skillsDir, "bad-playbook"), { recursive: true });
		fs.writeFileSync(
			path.join(skillsDir, "bad-playbook", "SKILL.md"),
			"---\nname: bad-playbook\ndescription: Outdated troubleshooting steps\ntags: [ops]\n---\n# Bad Playbook\nFollow outdated steps.\n",
		);

		const runtime = await bootstrapHarness({
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true, skillsDir },
			sleepCycleScheduler: false,
			improvements: false,
		});
		try {
			// Run 3 separate conversations where skill_read succeeds (0 I/O errors!) but the run triggers user_correction
			for (let i = 0; i < 3; i++) {
				const conv = await runtime.harness.createConversation({ tenant: TENANT });
				runtime.testModel.enqueueMainMany([
					{
						type: "tool_calls",
						calls: [{ id: `sr-${i}`, name: "skill_read", arguments: { name: "bad-playbook" } }],
					},
					{ type: "text", text: "Tried following the bad playbook." },
				]);
				const res = await runtime.harness.submitAndWait({
					conversationId: conv.conversationId,
					content: `No, actually that's wrong on attempt ${i + 1}; fix this.`,
				});
				expect(res.status).toBe("done");
				await runtime.harness.waitForIdle(conv.conversationId);
			}

			// Verify tool metric for skill_read had 0 I/O errors
			const toolMetrics = await runtime.capabilities.telemetry.getSkillMetrics(TENANT.tenantId, "tool");
			const skillReadMetric = toolMetrics.find((m) => m.name === "skill_read");
			expect(skillReadMetric?.calls).toBe(3);
			expect(skillReadMetric?.errors).toBe(0);

			// Yet run-level skill outcome attribution shows 3/3 degraded runs (100% runErrorRate)!
			const skillMetrics = await runtime.capabilities.telemetry.getSkillMetrics(TENANT.tenantId, "skill");
			const badMetric = skillMetrics.find((m) => m.name === "bad-playbook");
			expect(badMetric).toBeDefined();
			expect(badMetric?.runCalls).toBe(3);
			expect(badMetric?.runErrors).toBe(3);
			expect(badMetric?.runErrorRate).toBe(1);

			// SkillDojo evaluates health and auto-disables bad-playbook + logs to SimLog
			const dojo = new SkillDojo(runtime.capabilities.telemetry, {
				staleSkillDays: 30,
				maxErrorRate: 0.6,
				minErrorSamples: 3,
				simLog: runtime.simLog,
			});
			const evaluation = await dojo.evaluateHealth(TENANT.tenantId);
			expect(evaluation.newlyDisabled.map((d) => d.name)).toContain("bad-playbook");
			expect(evaluation.allDisabled).toContain("bad-playbook");

			const disableLogs = runtime.simLog.list({ tenantId: TENANT.tenantId, targetModule: "skill-dojo" });
			expect(disableLogs.some((e) => e.patchSummary.includes("bad-playbook") && e.outcome === "reverted")).toBe(true);

			// Re-enabling also emits a SimLog entry and clears disabled state
			await dojo.reenableSkill(TENANT.tenantId, "bad-playbook", { reason: "playbook updated" });
			expect(await runtime.capabilities.telemetry.listDisabledSkills(TENANT.tenantId)).not.toContain("bad-playbook");
			const allLogs = runtime.simLog.list({ tenantId: TENANT.tenantId, targetModule: "skill-dojo" });
			expect(allLogs.some((e) => e.patchSummary.includes('re-enabled skill "bad-playbook"'))).toBe(true);
		} finally {
			await runtime.close();
		}
	});

	it("detects verifier_revised, run_terminated, and slow_run friction signals deterministically with zero LLM calls", () => {
		const res = detectFrictionSignals({
			userMessage: "Check production status",
			assistantSummary: "Aborted",
			toolTrace: [],
			durationMs: 75_000,
			verifierRevisions: 2,
			terminated: true,
		});
		const kinds = new Set(res.signals.map((s) => s.kind));
		expect(kinds.has("slow_run")).toBe(true);
		expect(kinds.has("verifier_revised")).toBe(true);
		expect(kinds.has("run_terminated")).toBe(true);
		expect(computeRunOutcomeRating(res, true)).toBe(0.0);

		const clean = detectFrictionSignals({
			userMessage: "Hello",
			assistantSummary: "Hi there!",
			toolTrace: [],
			durationMs: 250,
		});
		expect(clean.score).toBe(0);
		expect(computeRunOutcomeRating(clean, false)).toBe(1.0);
	});
});
