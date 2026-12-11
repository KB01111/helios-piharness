import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadConfig, type AppConfig } from "./config.js";
import { ADMIN_PERMISSIONS, DEFAULT_PERMISSIONS } from "./contracts/tenant-context.js";
import { checkAgainstBaseline, loadEvalSet, readBaseline, writeBaseline } from "./evals/eval-set.js";
import { FrictionEvalHarvester, listStagedEvals } from "./evals/harvester.js";
import { ReplayEvalRunner } from "./evals/replay-runner.js";
import { aggregateParetoMetrics, type EvalCaseResult } from "./evals/types.js";
import { loadSkillCatalog } from "./extensions/skills-loader.ext.js";
import { bootstrapHarness } from "./index.js";
import { IMPROVEMENT_TARGETS, type ImprovementTarget } from "./learning/self-improve/candidate.js";
import type { ImprovementRunMode } from "./learning/self-improve/self-improver.js";
import { SimLog, type SimLogOutcome } from "./learning/sim-log.js";
import { SkillDojo } from "./learning/skill-dojo.js";
import {
	gateProposedSkillWithEval,
	listProposedSkills,
	promoteProposedSkill,
	rejectProposedSkill,
} from "./learning/skill-promotion.js";
import { AppDatabase } from "./memory/db.js";
import { SqliteTelemetryStore } from "./memory/sqlite-memory.js";

export interface CliIo {
	readonly stdout: (text: string) => void;
	readonly stderr: (text: string) => void;
	readonly env?: Readonly<Record<string, string | undefined>>;
}

function getFlag(args: readonly string[], name: string): string | undefined {
	const idx = args.indexOf(name);
	if (idx < 0 || idx + 1 >= args.length) return undefined;
	return args[idx + 1];
}

function hasFlag(args: readonly string[], name: string): boolean {
	return args.includes(name);
}

/**
 * Resolves the config for a CLI run. `--live` must reload the config with mock models disabled:
 * when mock mode was selected by `loadConfig` (no provider keys in env), the loaded `mainModel` /
 * `fastModel` specs are the deterministic `test` specs, so merely flipping `useMockModels` to
 * `false` afterwards would keep routing to the test provider. Reloading recomputes the real
 * defaults (and derived defaults such as the verifier) while still honoring explicit
 * `MAIN_MODEL` / `FAST_MODEL` env overrides.
 */
export function resolveCliConfig(env: Readonly<Record<string, string | undefined>>, live: boolean): AppConfig {
	return live ? loadConfig({ ...env, USE_MOCK_MODELS: "false" }) : loadConfig(env);
}

function hasProviderKey(env: Readonly<Record<string, string | undefined>>): boolean {
	return Boolean(env.ANTHROPIC_API_KEY || env.OPENAI_API_KEY || env.GEMINI_API_KEY || env.OPENROUTER_API_KEY);
}

const HELP_TEXT = [
	"Helios Pi Harness Operations CLI",
	"",
	"Usage: tsx src/cli.ts <command> [options]",
	"",
	"Commands:",
	"  eval [--live] [--update-baseline] [--concurrency N]",
	"      Run committed eval suite (mock or live) and check against baseline.json.",
	"  harvest [--tenant <id>] [--user <id>] [--min-friction N]",
	"      Mine high-friction episodes from app DB into <evalsDir>/staged/.",
	"  improve [--mode parallel|sequential] [--target core-prompt|tool-guidance|verifier-rubric|skill-draft] [--tenant <id>] [--live]",
	"      Run Propose -> Probe -> Contrastive Compose -> Gate self-improvement loop.",
	"  skills list",
	"      List active skills and proposed drafts.",
	"  skills health [--tenant <id>]",
	"      Show Skill Dojo health metrics (including run-level error rates).",
	"  skills promote <name>",
	"      Promote a proposed skill from _proposed/ to active.",
	"  skills gate <name> [--live]",
	"      Run the replay-eval gate for a proposed skill before promotion (exit 0 only when the gate passes).",
	"  skills reject <name>",
	"      Reject a proposed skill and write a tombstone.",
	"  skills reenable <name> [--tenant <id>] [--reason <text>]",
	"      Re-enable a Skill Dojo-disabled skill.",
	"  sim-log [--tenant <id>] [--target <module>] [--outcome win|failed|reverted|inconclusive] [--limit N]",
	"      Inspect append-only SIM log entries and summary statistics.",
	"",
].join("\n");

export async function runCli(argv: readonly string[], io?: CliIo): Promise<number> {
	const stdout = io?.stdout ?? ((text: string) => process.stdout.write(text));
	const stderr = io?.stderr ?? ((text: string) => process.stderr.write(text));
	const env = io?.env ?? process.env;
	const config = loadConfig(env);

	const [cmd, ...rest] = argv;
	if (!cmd || cmd === "--help" || cmd === "-h" || cmd === "help") {
		stdout(HELP_TEXT);
		return 0;
	}

	if (cmd === "eval") {
		const update = hasFlag(rest, "--update-baseline");
		const live = hasFlag(rest, "--live");
		const concurrencyRaw = getFlag(rest, "--concurrency");
		const concurrency = concurrencyRaw ? Math.max(1, Number.parseInt(concurrencyRaw, 10) || 3) : 3;

		if (live && !hasProviderKey(env)) {
			stderr("--live needs a provider API key; refusing to run on mock model\n");
			return 1;
		}
		const effectiveConfig = resolveCliConfig(env, live);
		if (
			live &&
			(effectiveConfig.mainModel.provider === "test" ||
				effectiveConfig.fastModel.provider === "test" ||
				effectiveConfig.fastModelFallbacks.some((f) => f.provider === "test"))
		) {
			stderr("--live resolved to the test/mock model specs; set MAIN_MODEL/FAST_MODEL to a real provider:model\n");
			return 1;
		}
		const { cases } = loadEvalSet(path.join(effectiveConfig.evalsDir, "cases"));
		if (cases.length === 0) {
			stderr(`No eval cases found in ${path.join(effectiveConfig.evalsDir, "cases")}\n`);
			return 1;
		}

		const runtime = await bootstrapHarness({
			config: {
				...effectiveConfig,
				piDbPath: ":memory:",
				appDbPath: ":memory:",
				sleepCycleSchedulerEnabled: false,
				improvementSchedulerEnabled: false,
			},
			improvements: false,
			applyActiveImprovements: false,
			sleepCycleScheduler: false,
		});
		const keepAlive = setInterval(() => undefined, 1_000);
		try {
			const runner = new ReplayEvalRunner({
				harness: runtime.harness,
				testModel: runtime.testModel,
				concurrency,
				...(live ? { judge: runtime.capabilities.fastModel } : {}),
			});
			if (live) {
				const suite = await runner.runSuite(cases);
				for (const r of suite.results) {
					stdout(
						`${r.passed ? "PASS" : "FAIL"} ${r.caseId} [${r.split}] tools=[${r.toolCalls.join(",")}] ${r.latencyMs}ms${r.passed ? "" : ` why="${r.failures.join("; ").slice(0, 200)}"`}\n`,
					);
				}
				const evolve = aggregateParetoMetrics(suite.results.filter((r: EvalCaseResult) => r.split === "evolve"));
				const heldOut = aggregateParetoMetrics(suite.results.filter((r: EvalCaseResult) => r.split === "held_out"));
				stdout(`live: ${JSON.stringify({ evolve, heldOut })}\n`);
				return evolve.safetyViolations + heldOut.safetyViolations > 0 ? 1 : 0;
			}

			const suite = await runner.runSuite(cases);
			const current = { evolve: suite.evolveMetrics, heldOut: suite.heldOutMetrics };
			for (const r of suite.results.filter((item) => !item.passed)) {
				stdout(`FAIL ${r.caseId}: ${r.failures.join("; ")}\n`);
			}
			const baselineFile = path.join(effectiveConfig.evalsDir, "baseline.json");
			if (update) {
				writeBaseline(baselineFile, current);
				stdout(`Baseline written to ${baselineFile}\n`);
				return 0;
			}
			const baseline = readBaseline(baselineFile);
			if (!baseline) {
				stderr(`No baseline at ${baselineFile}; run with --update-baseline first\n`);
				return 1;
			}
			const report = checkAgainstBaseline(current, baseline);
			for (const p of report.problems) stdout(`REGRESSION ${p}\n`);
			stdout(
				`evolve ${(current.evolve.passRate * 100).toFixed(0)}% (${current.evolve.caseCount}) | held-out ${(current.heldOut.passRate * 100).toFixed(0)}% (${current.heldOut.caseCount})\n`,
			);
			return report.ok ? 0 : 1;
		} finally {
			clearInterval(keepAlive);
			await runtime.close();
		}
	}

	if (cmd === "harvest") {
		const tenantId = getFlag(rest, "--tenant") ?? "default";
		const userId = getFlag(rest, "--user");
		const minFrictionRaw = getFlag(rest, "--min-friction");
		const minFrictionScore = minFrictionRaw
			? Math.max(1, Number.parseInt(minFrictionRaw, 10) || config.evalHarvestMinFriction)
			: config.evalHarvestMinFriction;

		const appDb = AppDatabase.open({ dbPath: config.appDbPath });
		try {
			const harvester = new FrictionEvalHarvester({
				evalsDir: config.evalsDir,
				appDb,
				minFrictionScore,
			});
			const report = await harvester.harvest(tenantId, { ...(userId ? { userId } : {}) });
			stdout(
				`${JSON.stringify(
					{
						tenantId,
						harvested: report.harvested.map((h) => ({ id: h.id, frictionScore: h.meta.frictionScore, filePath: h.filePath })),
						skipped: report.skipped,
					},
					null,
					2,
				)}\n`,
			);
			return 0;
		} finally {
			appDb.close();
		}
	}

	if (cmd === "improve") {
		const modeRaw = getFlag(rest, "--mode") ?? "parallel";
		if (modeRaw !== "parallel" && modeRaw !== "sequential") {
			stderr(`Invalid --mode "${modeRaw}" (expected "parallel" or "sequential")\n`);
			return 1;
		}
		const targetRaw = getFlag(rest, "--target") ?? "core-prompt";
		if (!(IMPROVEMENT_TARGETS as readonly string[]).includes(targetRaw)) {
			stderr(`Invalid --target "${targetRaw}"\n`);
			return 1;
		}
		const tenantId = getFlag(rest, "--tenant") ?? "default";
		const live = hasFlag(rest, "--live");

		if (live && !hasProviderKey(env)) {
			stderr("--live needs a provider API key; refusing to run on mock model\n");
			return 1;
		}
		const effectiveConfig = resolveCliConfig(env, live);
		if (
			live &&
			(effectiveConfig.mainModel.provider === "test" ||
				effectiveConfig.fastModel.provider === "test" ||
				effectiveConfig.fastModelFallbacks.some((f) => f.provider === "test"))
		) {
			stderr("--live resolved to the test/mock model specs; set MAIN_MODEL/FAST_MODEL to a real provider:model\n");
			return 1;
		}

		const runtime = await bootstrapHarness({
			config: {
				...effectiveConfig,
				piDbPath: ":memory:",
				sleepCycleSchedulerEnabled: false,
				improvementSchedulerEnabled: false,
			},
			sleepCycleScheduler: false,
			improvementScheduler: false,
		});
		const keepAlive = setInterval(() => undefined, 1_000);
		try {
			if (!runtime.improvements) {
				stderr("Self-improvement service is unavailable\n");
				return 1;
			}
			const report = await runtime.improvements.run(
				{
					tenantId,
					userId: "cli-operator",
					permissions: [...DEFAULT_PERMISSIONS, ADMIN_PERMISSIONS.improvements],
				},
				{
					mode: modeRaw as ImprovementRunMode,
					target: targetRaw as ImprovementTarget,
				},
			);
			stdout(`${JSON.stringify(report, null, 2)}\n`);
			return report.status === "eval_set_invalid" ? 1 : 0;
		} finally {
			clearInterval(keepAlive);
			await runtime.close();
		}
	}

	if (cmd === "skills") {
		const [sub, ...subArgs] = rest;
		if (sub === "list") {
			const active = loadSkillCatalog(config.skillsDir, []).map((s) => ({
				name: s.name,
				description: s.description,
				tags: s.tags,
			}));
			const proposed = listProposedSkills(config.skillsDir);
			stdout(`${JSON.stringify({ skillsDir: config.skillsDir, active, proposed }, null, 2)}\n`);
			return 0;
		}
		if (sub === "promote") {
			const name = subArgs[0];
			if (!name) {
				stderr("Usage: skills promote <name>\n");
				return 1;
			}
			const promoted = promoteProposedSkill(config.skillsDir, name);
			stdout(`${JSON.stringify({ promoted: true, ...promoted }, null, 2)}\n`);
			return 0;
		}
		if (sub === "gate") {
			const name = subArgs[0];
			if (!name || name.startsWith("--")) {
				stderr("Usage: skills gate <name> [--live]\n");
				return 1;
			}
			const live = hasFlag(subArgs, "--live");
			if (live && !hasProviderKey(env)) {
				stderr("--live needs a provider API key; refusing to run on mock model\n");
				return 1;
			}
			const effectiveConfig = resolveCliConfig(env, live);
			if (
				live &&
				(effectiveConfig.mainModel.provider === "test" ||
					effectiveConfig.fastModel.provider === "test" ||
					effectiveConfig.fastModelFallbacks.some((f) => f.provider === "test"))
			) {
				stderr("--live resolved to the test/mock model specs; set MAIN_MODEL/FAST_MODEL to a real provider:model\n");
				return 1;
			}

			let runtime: Awaited<ReturnType<typeof bootstrapHarness>>;
			try {
				runtime = await bootstrapHarness({
					config: {
						...effectiveConfig,
						piDbPath: ":memory:",
						appDbPath: ":memory:",
						sleepCycleSchedulerEnabled: false,
						improvementSchedulerEnabled: false,
					},
					improvements: false,
					applyActiveImprovements: false,
					sleepCycleScheduler: false,
				});
			} catch (error: unknown) {
				stderr(`${error instanceof Error ? error.message : String(error)}\n`);
				return 1;
			}
			const keepAlive = setInterval(() => undefined, 1_000);
			try {
				const { cases: committedCases } = loadEvalSet(path.join(effectiveConfig.evalsDir, "cases"));
				const stagedCases = listStagedEvals(effectiveConfig.evalsDir).map((record) => record.evalCase);
				const runner = new ReplayEvalRunner({
					harness: runtime.harness,
					testModel: runtime.testModel,
					...(live ? { judge: runtime.capabilities.fastModel } : {}),
				});
				const result = await gateProposedSkillWithEval(
					effectiveConfig.skillsDir,
					name,
					runner,
					[...committedCases, ...stagedCases],
				);
				stdout(`${JSON.stringify(result, null, 2)}\n`);
				return result.passed ? 0 : 1;
			} catch (error: unknown) {
				stderr(`${error instanceof Error ? error.message : String(error)}\n`);
				return 1;
			} finally {
				clearInterval(keepAlive);
				await runtime.close();
			}
		}
		if (sub === "reject") {
			const name = subArgs[0];
			if (!name) {
				stderr("Usage: skills reject <name>\n");
				return 1;
			}
			const removed = rejectProposedSkill(config.skillsDir, name);
			if (!removed) {
				stderr(`Proposed skill "${name}" not found\n`);
				return 1;
			}
			stdout(`${JSON.stringify({ rejected: true, name }, null, 2)}\n`);
			return 0;
		}
		if (sub === "health" || sub === "reenable") {
			const tenantId = getFlag(subArgs, "--tenant") ?? "default";
			const appDb = AppDatabase.open({ dbPath: config.appDbPath });
			try {
				const telemetry = new SqliteTelemetryStore(appDb);
				const simLog = new SimLog(appDb);
				const dojo = new SkillDojo(telemetry, { staleSkillDays: config.staleSkillDays, simLog });
				if (sub === "health") {
					const metrics = await dojo.getHealthReport(tenantId);
					stdout(`${JSON.stringify({ tenantId, metrics }, null, 2)}\n`);
					return 0;
				}
				const name = subArgs[0];
				if (!name || name.startsWith("--")) {
					stderr("Usage: skills reenable <name> [--tenant <id>] [--reason <text>]\n");
					return 1;
				}
				const reason = getFlag(subArgs, "--reason");
				await dojo.reenableSkill(tenantId, name, { ...(reason ? { reason } : {}) });
				stdout(`${JSON.stringify({ reenabled: true, tenantId, name }, null, 2)}\n`);
				return 0;
			} finally {
				appDb.close();
			}
		}
		stderr(`Unknown skills subcommand "${sub ?? ""}". Expected list|health|promote|gate|reject|reenable.\n`);
		return 1;
	}

	if (cmd === "sim-log") {
		const tenantId = getFlag(rest, "--tenant");
		const targetModule = getFlag(rest, "--target");
		const outcomeRaw = getFlag(rest, "--outcome");
		const validOutcomes = ["win", "failed", "reverted", "inconclusive"] as const;
		if (outcomeRaw && !(validOutcomes as readonly string[]).includes(outcomeRaw)) {
			stderr(`Invalid --outcome "${outcomeRaw}"\n`);
			return 1;
		}
		const limitRaw = getFlag(rest, "--limit");
		const limit = limitRaw ? Math.max(1, Math.min(500, Number.parseInt(limitRaw, 10) || 100)) : 100;

		const appDb = AppDatabase.open({ dbPath: config.appDbPath });
		try {
			const simLog = new SimLog(appDb);
			const entries = simLog.list({
				...(tenantId ? { tenantId } : {}),
				...(targetModule ? { targetModule } : {}),
				...(outcomeRaw ? { outcome: outcomeRaw as SimLogOutcome } : {}),
				limit,
			});
			const summary = simLog.summarize(tenantId);
			stdout(`${JSON.stringify({ entries, summary }, null, 2)}\n`);
			return 0;
		} finally {
			appDb.close();
		}
	}

	stderr(`Unknown command "${cmd}". Run with --help for usage.\n`);
	return 1;
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));
if (isMain) {
	runCli(process.argv.slice(2))
		.then((code) => {
			if (code !== 0) process.exitCode = code;
		})
		.catch((error: unknown) => {
			process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
			process.exit(1);
		});
}
