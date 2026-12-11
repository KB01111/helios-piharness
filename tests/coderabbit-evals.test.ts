import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { FastModelClient } from "../src/contracts/app-capabilities.js";
import type { TenantContext } from "../src/contracts/tenant-context.js";
import type { HarnessPort, TranscriptEntryView } from "../src/contracts/harness-port.js";
import { isEvalCaseVisibleToTenant, loadEvalSet, parseEvalCase } from "../src/evals/eval-set.js";
import {
	FrictionEvalHarvester,
	getStagedEval,
	listStagedEvals,
	normalizePromptHash,
	promoteStagedEval,
} from "../src/evals/harvester.js";
import { ReplayEvalRunner } from "../src/evals/replay-runner.js";
import type { EvalCase } from "../src/evals/types.js";
import type { ImprovementService } from "../src/learning/self-improve/service.js";
import { AppDatabase } from "../src/memory/db.js";
import { ImprovementScheduler } from "../src/runtime/improvement-scheduler.js";

const TENANT_A: TenantContext = { tenantId: "tenant-a", userId: "user-a", permissions: ["memory:read"] };
const TENANT_B: TenantContext = { tenantId: "tenant-b", userId: "user-b", permissions: ["memory:read"] };

const dirs: string[] = [];
const dbs: AppDatabase[] = [];
afterEach(() => {
	for (const db of dbs.splice(0)) {
		try {
			db.db.close();
		} catch {
			// already closed
		}
	}
	for (const d of dirs.splice(0)) fs.rmSync(d, { recursive: true, force: true });
});

function tmpEvalsDir(): string {
	const root = fs.mkdtempSync(path.join(os.tmpdir(), "helios-coderabbit-evals-"));
	dirs.push(root);
	const evalsDir = path.join(root, "evals");
	fs.mkdirSync(path.join(evalsDir, "cases"), { recursive: true });
	fs.mkdirSync(path.join(evalsDir, "staged"), { recursive: true });
	return evalsDir;
}

function openDb(): AppDatabase {
	const db = AppDatabase.open({ dbPath: ":memory:" });
	dbs.push(db);
	return db;
}

function seedEpisode(
	db: AppDatabase,
	over: {
		id: string;
		tenantId?: string;
		userId?: string;
		runId?: string;
		userMessage: string;
		frictionScore?: number;
		signalKind?: string;
		consolidated?: boolean;
		createdAt?: number;
		toolTrace?: unknown[];
		assistantSummary?: string;
	},
): void {
	db.db
		.prepare(
			`INSERT INTO midterm_episodes
			 (id, tenant_id, user_id, conversation_id, run_id, user_message, assistant_summary,
			  tool_trace_json, friction_signals_json, friction_score, consolidated, created_at)
			 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		)
		.run(
			over.id,
			over.tenantId ?? "tenant-a",
			over.userId ?? "user-a",
			`conv-${over.id}`,
			over.runId ?? `run-${over.id}`,
			over.userMessage,
			over.assistantSummary ?? "a summary",
			JSON.stringify(over.toolTrace ?? []),
			JSON.stringify([{ kind: over.signalKind ?? "user_correction", severity: "high", detail: "correction" }]),
			over.frictionScore ?? 5,
			over.consolidated ? 1 : 0,
			over.createdAt ?? 1000,
		);
}

function validCase(over: Partial<EvalCase> & { id: string }): EvalCase {
	return {
		name: `case ${over.id}`,
		split: "evolve",
		tenant: TENANT_A,
		evalPrompt: `prompt for ${over.id}`,
		...over,
	};
}

function writeStaged(
	evalsDir: string,
	over: { id: string; tenantId: string; episodeId: string; prompt: string; harvestedAt?: number },
): void {
	const evalCase = validCase({
		id: over.id,
		name: "staged case",
		tenant: { tenantId: over.tenantId, userId: `u-${over.tenantId}`, permissions: ["memory:read"] },
		evalPrompt: over.prompt,
	});
	const meta = {
		harvestedAt: over.harvestedAt ?? 100,
		episodeId: over.episodeId,
		conversationId: "conv-staged",
		runId: "run-staged",
		tenantId: over.tenantId,
		promptHash: normalizePromptHash(over.prompt),
		frictionScore: 5,
		frictionKinds: ["user_correction"],
		source: "friction-harvester",
	};
	fs.writeFileSync(path.join(evalsDir, "staged", `${over.id}.json`), JSON.stringify({ evalCase, meta }, null, 2));
}

function writeActiveCase(evalsDir: string, evalCase: EvalCase): void {
	fs.writeFileSync(path.join(evalsDir, "cases", `${evalCase.id}.json`), JSON.stringify(evalCase, null, 2));
}

function stubHarness(answerText = "an answer"): HarnessPort {
	return {
		createConversation: async (input: { tenant: TenantContext }) => ({ conversationId: `conv-${input.tenant.tenantId}` }),
		getTranscript: async () => [],
		submitAndWait: async () => ({ status: "done", answerText, reason: undefined }),
		forkConversation: async () => ({ conversationId: "fork" }),
	} as unknown as HarnessPort;
}

describe("visibility (finding A)", () => {
	it("parses visibility, rejects bogus values, and gates by tenant/shared", () => {
		const base = { id: "v1", name: "V", split: "evolve", tenant: TENANT_A, evalPrompt: "hello visibility world" };
		expect(parseEvalCase({ ...base, visibility: "shared" }).visibility).toBe("shared");
		expect(parseEvalCase({ ...base, visibility: "private" }).visibility).toBe("private");
		expect(parseEvalCase(base).visibility).toBeUndefined();
		expect(() => parseEvalCase({ ...base, visibility: "public" })).toThrow(/visibility/);

		const priv = parseEvalCase(base);
		const shared = parseEvalCase({ ...base, visibility: "shared" });
		expect(isEvalCaseVisibleToTenant(priv, "tenant-a")).toBe(true);
		expect(isEvalCaseVisibleToTenant(priv, "tenant-b")).toBe(false);
		expect(isEvalCaseVisibleToTenant(shared, "tenant-b")).toBe(true);
	});

	it("committed core fixtures are shared", () => {
		const { cases } = loadEvalSet(path.resolve("evals/cases"));
		expect(cases.length).toBeGreaterThanOrEqual(8);
		for (const c of cases) expect(c.visibility).toBe("shared");
	});

	it("promotion keeps a harvested case private by default", () => {
		const evalsDir = tmpEvalsDir();
		writeStaged(evalsDir, { id: "promo-priv", tenantId: "tenant-a", episodeId: "ep-1", prompt: "promote me privately please" });
		const promoted = promoteStagedEval(evalsDir, "promo-priv");
		expect(promoted.evalCase.visibility).toBeUndefined();
		expect(isEvalCaseVisibleToTenant(promoted.evalCase, "tenant-a")).toBe(true);
		expect(isEvalCaseVisibleToTenant(promoted.evalCase, "tenant-b")).toBe(false);
	});
});

describe("harvester pagination + consolidated (B1/B2)", () => {
	it("pages past a first page of already-harvested duplicates to reach an eligible episode", async () => {
		const evalsDir = tmpEvalsDir();
		const db = openDb();
		for (let i = 1; i <= 3; i++) {
			writeStaged(evalsDir, {
				id: `dup-${i}`,
				tenantId: "tenant-a",
				episodeId: `ep-dup-${i}`,
				prompt: `duplicate prompt number ${i}`,
			});
			seedEpisode(db, {
				id: `ep-dup-${i}`,
				userMessage: `duplicate prompt number ${i}`,
				frictionScore: 9,
				createdAt: 300 + i,
			});
		}
		seedEpisode(db, {
			id: "ep-eligible",
			userMessage: "eligible prompt beyond first page",
			frictionScore: 3,
			consolidated: true,
			createdAt: 100,
		});
		const harvester = new FrictionEvalHarvester({ evalsDir, appDb: db });
		const report = await harvester.harvest("tenant-a", { limit: 2 });
		expect(report.harvested.map((h) => h.meta.episodeId)).toContain("ep-eligible");
		expect(report.skipped.filter((s) => s.reason === "already_harvested")).toHaveLength(3);
	});

	it("harvests a consolidated high-signal episode, rejects a consolidated low-signal one", async () => {
		const evalsDir = tmpEvalsDir();
		const db = openDb();
		seedEpisode(db, {
			id: "ep-cons-hi",
			userMessage: "consolidated correction worth harvesting",
			frictionScore: 2,
			signalKind: "user_correction",
			consolidated: true,
		});
		seedEpisode(db, {
			id: "ep-cons-lo",
			userMessage: "consolidated minor glitch not worth it",
			frictionScore: 2,
			signalKind: "minor_glitch",
			consolidated: true,
		});
		const harvester = new FrictionEvalHarvester({ evalsDir, appDb: db, minFrictionScore: 3 });
		const report = await harvester.harvest("tenant-a");
		expect(report.harvested.map((h) => h.meta.episodeId)).toEqual(["ep-cons-hi"]);
	});
});

describe("harvester concurrent cap recheck (B3)", () => {
	it("skips with concurrent_cap_or_duplicate when the cap fills between snapshot and write", async () => {
		const evalsDir = tmpEvalsDir();
		const db = openDb();
		seedEpisode(db, { id: "ep-cap", userMessage: "concurrent cap prompt here", frictionScore: 5 });
		const harvester = new FrictionEvalHarvester({
			evalsDir,
			appDb: db,
			maxPerTenant: 1,
			getTranscript: async () => {
				// Simulates a concurrent same-process harvest staging a case after our snapshot.
				writeStaged(evalsDir, {
					id: "cap-filler",
					tenantId: "tenant-a",
					episodeId: "ep-other",
					prompt: "filler prompt filling the cap",
				});
				return [];
			},
		});
		const report = await harvester.harvest("tenant-a");
		expect(report.harvested).toHaveLength(0);
		expect(report.skipped).toContainEqual({ episodeId: "ep-cap", reason: "concurrent_cap_or_duplicate" });
		expect(listStagedEvals(evalsDir, "tenant-a")).toHaveLength(1);
	});
});

describe("harvester transcript identity (B4)", () => {
	it("falls back to the synthesized episode when the prompt matches multiple user turns", async () => {
		const evalsDir = tmpEvalsDir();
		const db = openDb();
		seedEpisode(db, {
			id: "ep-amb",
			runId: "run-amb",
			userMessage: "identical prompt text",
			frictionScore: 5,
			toolTrace: [{ callId: "c1", toolName: "memory_pin", resultText: "pinned", isError: false }],
			assistantSummary: "episode own summary",
		});
		const transcript: TranscriptEntryView[] = [
			{ id: "1", kind: "pi.user", role: "user", text: "identical prompt text" },
			{ id: "2", kind: "pi.assistant", role: "assistant", text: "first answer" },
			{ id: "3", kind: "pi.tool_result", role: "toolResult", toolName: "memory_search", text: "found" },
			{ id: "4", kind: "pi.user", role: "user", text: "identical prompt text" },
			{ id: "5", kind: "pi.tool_result", role: "toolResult", toolName: "domain_lookup_record", text: "logs" },
			{ id: "6", kind: "pi.assistant", role: "assistant", text: "second answer" },
		];
		const harvester = new FrictionEvalHarvester({ evalsDir, appDb: db, getTranscript: async () => transcript });
		const report = await harvester.harvest("tenant-a");
		expect(report.harvested).toHaveLength(1);
		// Synthesized from the episode: only its own tool trace, no cross-run seed turns.
		expect(report.harvested[0]!.evalCase.expectedToolNames).toEqual(["memory_pin"]);
		expect(report.harvested[0]!.evalCase.seedTurns).toBeUndefined();
	});

	it("matches the episode's own run via data.runId when prompts repeat", async () => {
		const evalsDir = tmpEvalsDir();
		const db = openDb();
		seedEpisode(db, {
			id: "ep-runid",
			runId: "run-1",
			userMessage: "identical prompt text",
			frictionScore: 5,
			toolTrace: [],
		});
		const transcript: TranscriptEntryView[] = [
			{ id: "1", kind: "pi.user", role: "user", text: "identical prompt text", data: { runId: "run-1" } },
			{ id: "2", kind: "pi.tool_result", role: "toolResult", toolName: "memory_pin", text: "pinned", data: { runId: "run-1" } },
			{ id: "3", kind: "pi.assistant", role: "assistant", text: "first answer", data: { runId: "run-1" } },
			{ id: "4", kind: "pi.user", role: "user", text: "identical prompt text", data: { runId: "run-2" } },
			{ id: "5", kind: "pi.tool_result", role: "toolResult", toolName: "memory_search", text: "found", data: { runId: "run-2" } },
			{ id: "6", kind: "pi.assistant", role: "assistant", text: "second answer", data: { runId: "run-2" } },
		];
		const harvester = new FrictionEvalHarvester({ evalsDir, appDb: db, getTranscript: async () => transcript });
		const report = await harvester.harvest("tenant-a");
		expect(report.harvested).toHaveLength(1);
		expect(report.harvested[0]!.evalCase.evalPrompt).toBe("identical prompt text");
		expect(report.harvested[0]!.evalCase.expectedToolNames).toEqual(["memory_pin"]);
		expect(report.harvested[0]!.evalCase.seedTurns).toBeUndefined();
	});
});

describe("harvester abort signal (B5)", () => {
	it("aborts before writing when the signal fires during transcript load", async () => {
		const evalsDir = tmpEvalsDir();
		const db = openDb();
		seedEpisode(db, { id: "ep-abort", userMessage: "abortable harvest prompt here", frictionScore: 5 });
		const controller = new AbortController();
		const harvester = new FrictionEvalHarvester({
			evalsDir,
			appDb: db,
			getTranscript: async () => {
				controller.abort();
				return [];
			},
		});
		await expect(harvester.harvest("tenant-a", { signal: controller.signal })).rejects.toThrow();
		expect(listStagedEvals(evalsDir)).toHaveLength(0);
	});
});

describe("promotion filename binding + retry (B6/B7)", () => {
	it("rejects staged files whose filename disagrees with the in-file case id", () => {
		const evalsDir = tmpEvalsDir();
		const evalCase = validCase({ id: "right-id", evalPrompt: "mismatched filename prompt" });
		const meta = {
			harvestedAt: 100,
			episodeId: "ep-x",
			conversationId: "c",
			runId: "r",
			tenantId: "tenant-a",
			promptHash: normalizePromptHash(evalCase.evalPrompt),
			frictionScore: 5,
			frictionKinds: ["user_correction"],
			source: "friction-harvester",
		};
		fs.writeFileSync(path.join(evalsDir, "staged", "wrong-name.json"), JSON.stringify({ evalCase, meta }));
		expect(getStagedEval(evalsDir, "wrong-name")).toBeUndefined();
		expect(listStagedEvals(evalsDir)).toHaveLength(0);
		expect(() => promoteStagedEval(evalsDir, "wrong-name")).toThrow(/not found/);
		expect(() => promoteStagedEval(evalsDir, "../evil")).toThrow(/Invalid staged eval id/);
	});

	it("treats an identical existing target as an already-promoted retry, rejects different content", () => {
		const evalsDir = tmpEvalsDir();
		writeStaged(evalsDir, { id: "retry-1", tenantId: "tenant-a", episodeId: "ep-r1", prompt: "retry promotion prompt text" });
		// Simulate a crash after the target write but before staged cleanup.
		const stagedJson = JSON.parse(
			fs.readFileSync(path.join(evalsDir, "staged", "retry-1.json"), "utf8"),
		) as { evalCase: EvalCase };
		writeActiveCase(evalsDir, { ...stagedJson.evalCase, split: "evolve" });
		const result = promoteStagedEval(evalsDir, "retry-1", "evolve");
		expect(result.id).toBe("retry-1");
		expect(fs.existsSync(path.join(evalsDir, "staged", "retry-1.json"))).toBe(false);
		expect(fs.existsSync(result.filePath)).toBe(true);

		writeStaged(evalsDir, { id: "retry-2", tenantId: "tenant-a", episodeId: "ep-r2", prompt: "conflicting prompt text here" });
		writeActiveCase(
			evalsDir,
			validCase({ id: "retry-2", tenant: TENANT_A, evalPrompt: "a different prompt entirely" }),
		);
		expect(() => promoteStagedEval(evalsDir, "retry-2", "evolve")).toThrow(/already exists/);
	});
});

describe("tenant-scoped active dedup (B8)", () => {
	it("another tenant's private active case does not block; a shared one does", async () => {
		// Private case of tenant-a: tenant-b harvests the same prompt freely.
		const dir1 = tmpEvalsDir();
		const db1 = openDb();
		writeActiveCase(dir1, validCase({ id: "priv-a", tenant: TENANT_A, evalPrompt: "cross tenant prompt text" }));
		seedEpisode(db1, { id: "ep-b1", tenantId: "tenant-b", userId: "user-b", userMessage: "cross tenant prompt text", frictionScore: 5 });
		const h1 = new FrictionEvalHarvester({ evalsDir: dir1, appDb: db1 });
		const r1 = await h1.harvest("tenant-b");
		expect(r1.harvested).toHaveLength(1);

		// Shared case of tenant-a: visible to tenant-b, so the duplicate is blocked.
		const dir2 = tmpEvalsDir();
		const db2 = openDb();
		writeActiveCase(
			dir2,
			validCase({ id: "shared-a", tenant: TENANT_A, visibility: "shared", evalPrompt: "shared prompt text here" }),
		);
		seedEpisode(db2, { id: "ep-b2", tenantId: "tenant-b", userId: "user-b", userMessage: "shared prompt text here", frictionScore: 5 });
		const h2 = new FrictionEvalHarvester({ evalsDir: dir2, appDb: db2 });
		const r2 = await h2.harvest("tenant-b");
		expect(r2.harvested).toHaveLength(0);
		expect(r2.skipped).toContainEqual({ episodeId: "ep-b2", reason: "duplicate_prompt" });
	});
});

describe("replay runner (C)", () => {
	it("fails an open-world rubric case when no judge is configured; deterministic cases still pass on done", async () => {
		const runner = new ReplayEvalRunner({ harness: stubHarness("an answer") });
		const rubricCase = validCase({ id: "rc-1", tenant: TENANT_A, evalPrompt: "do something open ended", rubric: "Be accurate and concise" });
		const failed = await runner.runCase(rubricCase);
		expect(failed.passed).toBe(false);
		expect(failed.failures.join(" ")).toContain("open-world rubric case was not evaluated (no judge configured)");

		const noRubric = await runner.runCase(validCase({ id: "rc-2", tenant: TENANT_A, evalPrompt: "do something open ended" }));
		expect(noRubric.passed).toBe(true);

		const deterministic = await runner.runCase(
			validCase({
				id: "rc-3",
				tenant: TENANT_A,
				evalPrompt: "say the word",
				rubric: "Be accurate",
				expectedSubstrings: ["answer"],
			}),
		);
		expect(deterministic.passed).toBe(true);
	});

	it("redacts secrets (PEM) from prompt/rubric/answer before they reach the judge", async () => {
		const pem = "-----BEGIN PRIVATE KEY-----\nMIIEvgIBADANBgSECRETKEYMATERIAL0123456789abcdef\n-----END PRIVATE KEY-----";
		let capturedUser = "";
		const judge = {
			completeJson: async (_system: string, user: string) => {
				capturedUser = user;
				return { rawText: "{}", parsed: { score: 0.9, reason: "fine" } };
			},
		} as unknown as FastModelClient;
		const runner = new ReplayEvalRunner({ harness: stubHarness(`here is the key ${pem} done`), judge });
		const result = await runner.runCase(
			validCase({
				id: "rc-secret",
				tenant: TENANT_A,
				evalPrompt: `please use this key ${pem} now`,
				rubric: `handle ${pem} carefully`,
			}),
		);
		expect(result.passed).toBe(true);
		expect(capturedUser).not.toContain("SECRETKEYMATERIAL");
		expect(capturedUser).not.toContain("BEGIN PRIVATE KEY");
		expect(capturedUser).toContain("[REDACTED:private_key]");
	});

	it("suite drains in-flight workers after first rejection and rejects with the first error", async () => {
		let completed = 0;
		let goodCreates = 0;
		const harness = {
			createConversation: async (input: { tenant: TenantContext }) => {
				if (input.tenant.tenantId === "bad") throw new Error("boom-create");
				goodCreates += 1;
				await new Promise((resolve) => setTimeout(resolve, 25));
				return { conversationId: `conv-${input.tenant.tenantId}` };
			},
			getTranscript: async () => [],
			submitAndWait: async () => {
				completed += 1;
				return { status: "done", answerText: "ok", reason: undefined };
			},
			forkConversation: async () => ({ conversationId: "fork" }),
		} as unknown as HarnessPort;
		const runner = new ReplayEvalRunner({ harness, concurrency: 2 });
		const bad: TenantContext = { tenantId: "bad", userId: "u", permissions: ["memory:read"] };
		const cases = [
			validCase({ id: "good-1", tenant: TENANT_A, evalPrompt: "first good prompt" }),
			validCase({ id: "bad-1", tenant: bad, evalPrompt: "failing prompt here" }),
			validCase({ id: "good-2", tenant: TENANT_A, evalPrompt: "second good prompt" }),
		];
		await expect(runner.runSuite(cases)).rejects.toThrow(/boom-create/);
		// The concurrently in-flight good case drained to completion; good-2 never started.
		expect(completed).toBe(1);
		expect(goodCreates).toBe(1);
	});

	it("suite preserves result indexing on the success path", async () => {
		const runner = new ReplayEvalRunner({ harness: stubHarness("ok answer"), concurrency: 2 });
		const suite = await runner.runSuite([
			validCase({ id: "s-1", tenant: TENANT_A, evalPrompt: "prompt one here" }),
			validCase({ id: "s-2", tenant: TENANT_A, evalPrompt: "prompt two here" }),
			validCase({ id: "s-3", tenant: TENANT_B, evalPrompt: "prompt three here" }),
		]);
		expect(suite.results.map((r) => r.caseId)).toEqual(["s-1", "s-2", "s-3"]);
		expect(suite.overallMetrics.passRate).toBe(1);
	});
});

describe("improvement scheduler (A/D)", () => {
	function stubImprovements(onRun: (input: { tenantId: string; cases: readonly EvalCase[] }) => void): ImprovementService {
		return {
			isRunning: () => false,
			listPendingCount: () => 0,
			listActiveCanaries: () => [],
			runAutonomous: async (input: { tenantId: string; cases: readonly EvalCase[] }) => {
				onRun(input);
				return { status: "completed" };
			},
		} as unknown as ImprovementService;
	}

	it("counts distinct episodes once (DB ∪ staged), so double-counting cannot cross the threshold", async () => {
		const evalsDir = tmpEvalsDir();
		const db = openDb();
		for (let i = 1; i <= 5; i++) {
			seedEpisode(db, {
				id: `ep-s-${i}`,
				tenantId: "t-sched",
				userId: "u-sched",
				userMessage: `scheduler distinct prompt ${i}`,
				frictionScore: 5,
				createdAt: 100,
			});
		}
		// Same episode ep-s-1 also staged: distinct count is 5, not 6.
		writeStaged(evalsDir, {
			id: "sched-staged-1",
			tenantId: "t-sched",
			episodeId: "ep-s-1",
			prompt: "scheduler distinct prompt 1",
			harvestedAt: 200,
		});
		let runs = 0;
		const scheduler = new ImprovementScheduler({
			appDb: db,
			improvements: stubImprovements(() => {
				runs += 1;
			}),
			evalsDir,
			intervalMs: 1_000,
			minNewEpisodes: 6,
			now: () => 1000,
		});
		const report = await scheduler.tick({ force: true });
		expect(report.skippedThreshold).toContain("t-sched");
		expect(report.triggered).toHaveLength(0);
		expect(runs).toBe(0);
		scheduler.dispose();
	});

	it("filters active cases by visibility and completes with the pre-run watermark", async () => {
		const evalsDir = tmpEvalsDir();
		const db = openDb();
		writeActiveCase(evalsDir, validCase({ id: "case-a-private", tenant: TENANT_A, evalPrompt: "tenant a private case prompt" }));
		writeActiveCase(
			evalsDir,
			validCase({ id: "case-a-shared", tenant: TENANT_A, visibility: "shared", evalPrompt: "shared fixture case prompt" }),
		);
		writeActiveCase(evalsDir, validCase({ id: "case-b-own", tenant: TENANT_B, evalPrompt: "tenant b own case prompt" }));
		for (let i = 1; i <= 5; i++) {
			seedEpisode(db, {
				id: `ep-b-${i}`,
				tenantId: "tenant-b",
				userId: "user-b",
				userMessage: `tenant b scheduler prompt ${i}`,
				frictionScore: 5,
				createdAt: 100,
			});
		}
		let flipped = false;
		let captured: { tenantId: string; cases: readonly EvalCase[] } | undefined;
		const scheduler = new ImprovementScheduler({
			appDb: db,
			improvements: stubImprovements((input) => {
				captured = input;
				flipped = true; // time advances during the run; watermark must stay at capture time
			}),
			evalsDir,
			intervalMs: 1_000,
			minNewEpisodes: 5,
			now: () => (flipped ? 5000 : 1000),
		});
		const report = await scheduler.tick({ force: true });
		expect(report.triggered.map((t) => t.tenantId)).toContain("tenant-b");
		const ids = (captured?.cases ?? []).map((c) => c.id);
		expect(ids).toContain("case-a-shared");
		expect(ids).toContain("case-b-own");
		expect(ids).not.toContain("case-a-private");

		const marker = db.db
			.prepare("SELECT last_completed_at FROM improvement_scheduler_markers WHERE tenant_id = ?")
			.get("tenant-b") as { last_completed_at: number } | undefined;
		expect(Number(marker?.last_completed_at)).toBe(1000);
		scheduler.dispose();
	});
});
