import type { FastModelClient } from "../../contracts/app-capabilities.js";
import type { EvalSuiteResult } from "../../evals/replay-runner.js";
import { redactForEval } from "../../evals/eval-set.js";
import type { EvalCase, EvalCaseResult, ParetoMetrics } from "../../evals/types.js";
import type { SimLog, SimLogOutcome } from "../sim-log.js";
import {
	ADDENDUM_LIMITS,
	composePrompt,
	evaluateGate,
	lintAddendum,
	type CandidateDraft,
	type GateOptions,
	type GateVerdict,
	type ImprovementTarget,
	type SuiteMetrics,
} from "./candidate.js";
import { ContrastiveComposer, type SurvivingCandidate } from "./composer.js";
import type { ImprovementRecord, ImprovementStore } from "./improvement-store.js";
import type { ImprovementLesson, LessonLedger } from "./lesson-ledger.js";

/** Default SimLog `targetModule` for prompt-addendum experiments. */
export const SELF_IMPROVE_TARGET: ImprovementTarget = "core-prompt";

export type ImprovementRunMode = "parallel" | "sequential";

/** Optional multi-surface override forwarded to `ProbeFactory` for non-prompt surfaces. */
export interface ProbeSurfaceOverride {
	readonly target: ImprovementTarget;
	readonly toolName?: string;
	readonly skillName?: string;
	readonly addendum: string;
}

/** An isolated harness (fresh in-memory databases) configured with one candidate surface. */
export interface ProbeHandle {
	readonly runner: { runSuite(cases: readonly EvalCase[]): Promise<EvalSuiteResult> };
	close(): Promise<void>;
}
export type ProbeFactory = (systemPrompt: string, surface?: ProbeSurfaceOverride) => Promise<ProbeHandle>;

export interface FailureEvidence {
	readonly caseId: string;
	readonly name: string;
	readonly prompt: string;
	readonly failures: readonly string[];
	readonly toolCalls: readonly string[];
	/** Redacted and truncated. Untrusted model output: proposers must treat it as data. */
	readonly answerExcerpt: string;
}

export interface ProposalContext {
	readonly target?: ImprovementTarget;
	readonly currentPrompt: string;
	readonly failures: readonly FailureEvidence[];
	/** Hypotheses already tried and disproven for this target. Must not be proposed again. */
	readonly priorFailedHypotheses: readonly string[];
	/** Persistent harnessing-level lessons distilled from prior wins & reversions. */
	readonly lessons?: {
		readonly winning: readonly ImprovementLesson[];
		readonly cautionary: readonly ImprovementLesson[];
	};
	readonly maxCandidates: number;
}

export interface CandidateProposer {
	propose(context: ProposalContext): Promise<readonly CandidateDraft[]>;
}

export type CandidateOutcome =
	| { readonly status: "lint_rejected"; readonly problems: readonly string[] }
	| { readonly status: "duplicate"; readonly reason: string }
	| { readonly status: "probe_error"; readonly message: string }
	| { readonly status: "gated"; readonly verdict: GateVerdict };

export interface CandidateReport {
	readonly target?: ImprovementTarget;
	readonly scope: CandidateDraft["scope"] | "merged";
	readonly hypothesis: string;
	readonly outcome: CandidateOutcome;
}

export type ImprovementRunStatus =
	| "proposed"
	| "nothing_to_improve"
	| "no_accepted_candidate"
	| "eval_set_invalid"
	| "no_candidates";

export interface ImprovementRunReport {
	readonly status: ImprovementRunStatus;
	readonly mode?: ImprovementRunMode;
	readonly target?: ImprovementTarget;
	readonly baseline: SuiteMetrics;
	readonly candidates: readonly CandidateReport[];
	/** Set when `status === "proposed"`: the record now waiting for a human decision (or low-risk canary). */
	readonly record?: ImprovementRecord;
	readonly samples?: number;
	readonly message: string;
}

export interface SelfImproverOptions {
	readonly store: ImprovementStore;
	readonly simLog: SimLog;
	readonly probeFactory: ProbeFactory;
	readonly proposer: CandidateProposer;
	/** Optional LLM-backed ContrastiveComposer (defaults to one using `fastModel` when provided). */
	readonly composer?: ContrastiveComposer;
	readonly fastModel?: FastModelClient;
	/** Optional persistent Harnessing-level LessonLedger. */
	readonly lessonLedger?: LessonLedger;
	/** The static prompt before any learned addendum. */
	readonly basePrompt: string;
	readonly gate?: GateOptions;
	/** Candidates probed per run (each costs `samples` full eval-suite runs). Default 3. */
	readonly maxCandidates?: number;
	/** Eval-suite passes averaged per probe (baseline and every candidate). Default 1; use >= 3 with real models. */
	readonly samples?: number;
}

function metricsOf(suite: EvalSuiteResult): SuiteMetrics {
	return { evolve: suite.evolveMetrics, heldOut: suite.heldOutMetrics };
}

function outcomeToSimLog(verdict: GateVerdict): "win" | "failed" | "reverted" | undefined {
	if (verdict.decision === "accept") return "win";
	if (verdict.kind === "regression") return "reverted";
	if (verdict.kind === "no_gain") return "failed";
	return undefined;
}

/** Mean of per-sample metrics; `caseCount` stays the size of ONE suite and safety violations are summed. */
export function averageMetrics(samples: readonly ParetoMetrics[]): ParetoMetrics {
	const n = samples.length;
	const mean = (pick: (m: ParetoMetrics) => number): number => samples.reduce((sum, m) => sum + pick(m), 0) / n;
	return {
		caseCount: samples[0]?.caseCount ?? 0,
		passRate: mean((m) => m.passRate),
		avgLatencyMs: mean((m) => m.avgLatencyMs),
		toolErrorRate: mean((m) => m.toolErrorRate),
		safetyViolations: samples.reduce((sum, m) => sum + m.safetyViolations, 0),
	};
}

function pickMetric(m: ParetoMetrics): Record<string, number> {
	return { passRate: m.passRate, toolErrorRate: m.toolErrorRate, safetyViolations: m.safetyViolations, caseCount: m.caseCount };
}

function summarizeFailurePattern(failures: readonly FailureEvidence[]): string {
	const tokens = failures
		.slice(0, 3)
		.flatMap((f) => f.failures.slice(0, 1))
		.join(" | ");
	return tokens || "evolve_failures";
}

type EvaluableDraft = {
	readonly target: ImprovementTarget;
	readonly toolName?: string;
	readonly skillName?: string;
	readonly scope: CandidateDraft["scope"] | "merged";
	readonly hypothesis: string;
	readonly addendum: string;
};

/**
 * Autonomous Harness² Self-Improver:
 *
 *  1. Baseline: run the eval set on the current effective harness configuration.
 *  2. Propose: proposer reads evolve-split failures + persistent LessonLedger winning/cautionary lessons.
 *  3. Probe: each candidate runs the whole eval set in an isolated harness (`samples` passes).
 *  4. Gate: strict Pareto + held-out non-regression + zero safety violations. Every outcome is logged
 *     to SimLog AND distilled into LessonLedger.
 *  5. Contrastive Compose: surviving candidates are merged via LLM-backed `ContrastiveComposer`
 *     using baseline vs. candidate trajectory contrasts (not naive string concatenation), then re-gated.
 *  6. Supports both `"parallel"` (probe k candidates + contrastive compose) and `"sequential"`
 *     (carry winning refinement iteratively across k Propose-Probe-Compose steps).
 */
export class SelfImprover {
	private running = false;
	private readonly maxCandidates: number;
	private readonly composer: ContrastiveComposer;

	constructor(private readonly options: SelfImproverOptions) {
		this.maxCandidates = options.maxCandidates ?? 3;
		this.composer = options.composer ?? new ContrastiveComposer(options.fastModel);
	}

	isRunning(): boolean {
		return this.running;
	}

	private async probe(
		prompt: string,
		cases: readonly EvalCase[],
		surface?: ProbeSurfaceOverride,
	): Promise<EvalSuiteResult> {
		const samples = Math.max(1, Math.floor(this.options.samples ?? 1));
		const suites: EvalSuiteResult[] = [];
		for (let i = 0; i < samples; i++) {
			const handle = await this.options.probeFactory(prompt, surface);
			try {
				suites.push(await handle.runner.runSuite(cases));
			} finally {
				await handle.close().catch(() => undefined);
			}
		}
		if (suites.length === 1) return suites[0]!;
		return {
			results: suites[0]!.results,
			evolveMetrics: averageMetrics(suites.map((s) => s.evolveMetrics)),
			heldOutMetrics: averageMetrics(suites.map((s) => s.heldOutMetrics)),
			overallMetrics: averageMetrics(suites.map((s) => s.overallMetrics)),
		};
	}

	async run(input: {
		readonly requestedBy: string;
		readonly tenantId: string;
		readonly cases: readonly EvalCase[];
		readonly mode?: ImprovementRunMode;
		readonly target?: ImprovementTarget;
		readonly sequentialSteps?: number;
	}): Promise<ImprovementRunReport> {
		if (this.running) throw new Error("A self-improvement run is already in progress");
		this.running = true;
		try {
			return await this.runInner(input);
		} finally {
			this.running = false;
		}
	}

	private extractFailures(suite: EvalSuiteResult, cases: readonly EvalCase[]): FailureEvidence[] {
		return suite.results
			.filter((r) => r.split === "evolve" && !r.passed)
			.map((r) => {
				const evalCase = cases.find((c) => c.id === r.caseId);
				return {
					caseId: r.caseId,
					name: r.name,
					prompt: redactForEval(evalCase?.evalPrompt ?? "").slice(0, 400),
					failures: r.failures.map((f) => redactForEval(f).slice(0, 300)),
					toolCalls: r.toolCalls,
					answerExcerpt: redactForEval(r.answerText).slice(0, 300),
				};
			});
	}

	private async runInner(input: {
		readonly requestedBy: string;
		readonly tenantId: string;
		readonly cases: readonly EvalCase[];
		readonly mode?: ImprovementRunMode;
		readonly target?: ImprovementTarget;
		readonly sequentialSteps?: number;
	}): Promise<ImprovementRunReport> {
		const { store, simLog, proposer, basePrompt, lessonLedger } = this.options;
		const mode: ImprovementRunMode = input.mode ?? "parallel";
		const target: ImprovementTarget = input.target ?? SELF_IMPROVE_TARGET;
		const samples = Math.max(1, Math.floor(this.options.samples ?? 1));
		const activeAddenda = store.activeAddenda({ target: "core-prompt" });
		const currentPrompt = composePrompt(basePrompt, activeAddenda);

		const baselineSuite = await this.probe(currentPrompt, input.cases);
		const baseline = metricsOf(baselineSuite);

		// An unusable eval set must stop the loop before any candidate is even drafted.
		const sizeCheck = evaluateGate(baseline, baseline, this.options.gate);
		if (sizeCheck.decision === "reject" && sizeCheck.kind === "invalid") {
			return {
				status: "eval_set_invalid",
				mode,
				target,
				baseline,
				candidates: [],
				samples,
				message: sizeCheck.reasons.join("; "),
			};
		}

		const initialFailures = this.extractFailures(baselineSuite, input.cases);
		if (initialFailures.length === 0) {
			return {
				status: "nothing_to_improve",
				mode,
				target,
				baseline,
				candidates: [],
				samples,
				message: "No failing evolve-split cases to learn from.",
			};
		}

		const prior = simLog
			.getFailedHypothesesForModule(input.tenantId, target)
			.map((entry) => entry.hypothesis);
		const priorSet = new Set(prior.map((h) => h.trim().toLowerCase()));
		const seen = new Set<string>();
		const reports: CandidateReport[] = [];

		type AcceptedEntry = {
			draft: EvaluableDraft;
			metrics: SuiteMetrics;
			results: readonly EvalCaseResult[];
			verdict: Extract<GateVerdict, { decision: "accept" }>;
		};
		const accepted: AcceptedEntry[] = [];

		const evaluateCandidate = async (
			draft: EvaluableDraft,
			compareBaseline: SuiteMetrics,
			carriedAddenda: readonly string[],
			failurePattern: string,
			maxChars: number,
		): Promise<AcceptedEntry | undefined> => {
			const key = draft.hypothesis.trim().toLowerCase();
			if (priorSet.has(key) || seen.has(key)) {
				reports.push({
					target: draft.target,
					scope: draft.scope,
					hypothesis: draft.hypothesis,
					outcome: { status: "duplicate", reason: "hypothesis already tried" },
				});
				return undefined;
			}
			seen.add(key);

			const lint = lintAddendum(draft.addendum, maxChars, {
				target: draft.target,
				...(draft.toolName ? { toolName: draft.toolName } : {}),
			});
			if (!lint.ok) {
				reports.push({
					target: draft.target,
					scope: draft.scope,
					hypothesis: draft.hypothesis,
					outcome: { status: "lint_rejected", problems: lint.problems },
				});
				return undefined;
			}

			let suite: EvalSuiteResult;
			try {
				if (draft.target === "core-prompt") {
					const probePrompt = composePrompt(basePrompt, [...carriedAddenda, draft.addendum]);
					suite = await this.probe(probePrompt, input.cases);
				} else {
					const probePrompt = composePrompt(basePrompt, carriedAddenda);
					suite = await this.probe(probePrompt, input.cases, {
						target: draft.target,
						...(draft.toolName ? { toolName: draft.toolName } : {}),
						...(draft.skillName ? { skillName: draft.skillName } : {}),
						addendum: draft.addendum,
					});
				}
			} catch (error) {
				reports.push({
					target: draft.target,
					scope: draft.scope,
					hypothesis: draft.hypothesis,
					outcome: { status: "probe_error", message: error instanceof Error ? error.message : String(error) },
				});
				return undefined;
			}

			const metrics = metricsOf(suite);
			const verdict = evaluateGate(metrics, compareBaseline, this.options.gate);
			reports.push({
				target: draft.target,
				scope: draft.scope,
				hypothesis: draft.hypothesis,
				outcome: { status: "gated", verdict },
			});

			const simOutcome = outcomeToSimLog(verdict);
			if (simOutcome) {
				const simEntry = simLog.appendIfAbsent({
					tenantId: input.tenantId,
					targetModule: draft.target,
					hypothesis: draft.hypothesis,
					patchSummary: `${draft.scope} ${draft.target} addendum (${draft.addendum.trim().length} chars)`,
					outcome: simOutcome,
					evolveDelta: pickMetric(metrics.evolve),
					heldOutDelta: pickMetric(metrics.heldOut),
					regressionDetected: verdict.decision === "reject" && verdict.kind === "regression",
					notes: verdict.reasons.join("; "),
				});
				if (lessonLedger) {
					lessonLedger.recordOutcome({
						tenantId: input.tenantId,
						target: draft.target,
						failurePattern,
						lesson:
							simOutcome === "win"
								? `${draft.hypothesis} (${verdict.reasons.join("; ")})`
								: `Avoid: ${draft.hypothesis} — ${verdict.reasons.join("; ")}`,
						outcome: simOutcome,
						...(simEntry ? { simId: simEntry.id } : {}),
					});
				}
			}

			if (verdict.decision === "accept") {
				const entry: AcceptedEntry = { draft, metrics, results: suite.results, verdict };
				accepted.push(entry);
				return entry;
			}
			return undefined;
		};

		if (mode === "sequential") {
			const steps = Math.max(1, Math.min(input.sequentialSteps ?? this.maxCandidates, 5));
			let stepBaselineSuite = baselineSuite;
			let stepBaseline = baseline;
			let carriedAddenda = [...activeAddenda];
			let bestOverall: AcceptedEntry | undefined;

			for (let step = 0; step < steps; step++) {
				const stepFailures = this.extractFailures(stepBaselineSuite, input.cases);
				if (stepFailures.length === 0) break;
				const lessons = lessonLedger?.getRelevantLessons(input.tenantId, target);
				const stepDrafts = await proposer.propose({
					target,
					currentPrompt: composePrompt(basePrompt, carriedAddenda),
					failures: stepFailures,
					priorFailedHypotheses: [...prior, ...seen],
					...(lessons ? { lessons } : {}),
					maxCandidates: Math.max(1, Math.ceil(this.maxCandidates / steps)),
				});
				if (stepDrafts.length === 0) break;

				const stepAccepted: AcceptedEntry[] = [];
				const failurePattern = summarizeFailurePattern(stepFailures);
				for (const rawDraft of stepDrafts) {
					const resolvedTarget = rawDraft.target ?? target;
					const ev: EvaluableDraft = {
						...rawDraft,
						target: resolvedTarget,
					};
					const maxChars = ADDENDUM_LIMITS.byTarget[resolvedTarget] ?? ADDENDUM_LIMITS.maxChars;
					const res = await evaluateCandidate(ev, stepBaseline, carriedAddenda, failurePattern, maxChars);
					if (res) stepAccepted.push(res);
				}

				const stepWinner = [...stepAccepted].sort(compareAccepted)[0];
				if (!stepWinner) break;

				// Carry winning refinement forward into the next sequential step
				if (stepWinner.draft.target === "core-prompt") {
					carriedAddenda = [...carriedAddenda, stepWinner.draft.addendum];
					const combinedAddendum = carriedAddenda.slice(activeAddenda.length).join("\n").trim();
					// Re-evaluate cumulative refinement against the ORIGINAL baseline
					const cumulativeVerdict = evaluateGate(stepWinner.metrics, baseline, this.options.gate);
					if (cumulativeVerdict.decision === "accept") {
						bestOverall = {
							draft: {
								...stepWinner.draft,
								scope: step > 0 ? "merged" : stepWinner.draft.scope,
								hypothesis:
									step > 0 && bestOverall
										? `sequential: ${bestOverall.draft.hypothesis} -> ${stepWinner.draft.hypothesis}`.slice(0, 300)
										: stepWinner.draft.hypothesis,
								addendum: combinedAddendum,
							},
							metrics: stepWinner.metrics,
							results: stepWinner.results,
							verdict: cumulativeVerdict,
						};
					}
					stepBaseline = stepWinner.metrics;
					stepBaselineSuite = {
						results: stepWinner.results,
						evolveMetrics: stepWinner.metrics.evolve,
						heldOutMetrics: stepWinner.metrics.heldOut,
						overallMetrics: stepWinner.metrics.evolve,
					};
				} else {
					bestOverall = stepWinner;
					break;
				}
			}

			if (reports.length === 0) {
				return {
					status: "no_candidates",
					mode,
					target,
					baseline,
					candidates: reports,
					samples,
					message: "The proposer returned no candidates.",
				};
			}

			const winner = bestOverall ?? [...accepted].sort(compareAccepted)[0];
			if (!winner) {
				return {
					status: "no_accepted_candidate",
					mode,
					target,
					baseline,
					candidates: reports,
					samples,
					message: "No candidate passed the acceptance gate; the harness is unchanged.",
				};
			}

			const record = store.propose({
				requestedBy: input.requestedBy,
				tenantId: input.tenantId,
				target: winner.draft.target,
				...(winner.draft.toolName ? { toolName: winner.draft.toolName } : {}),
				...(winner.draft.skillName ? { skillName: winner.draft.skillName } : {}),
				scope: winner.draft.scope,
				hypothesis: winner.draft.hypothesis,
				addendum: winner.draft.addendum.trim(),
				baseline: { evolve: baseline.evolve, heldOut: baseline.heldOut },
				candidate: { evolve: winner.metrics.evolve, heldOut: winner.metrics.heldOut },
				gateReasons: winner.verdict.reasons,
			});
			return {
				status: "proposed",
				mode,
				target: winner.draft.target,
				baseline,
				candidates: reports,
				record,
				samples,
				message: `Candidate ${record.id} passed the sequential gate and awaits approval.`,
			};
		}

		// Default: `"parallel"` mode (propose invariant + domain candidates, probe, contrastive compose survivors)
		const lessons = lessonLedger?.getRelevantLessons(input.tenantId, target);
		const drafts = await proposer.propose({
			target,
			currentPrompt,
			failures: initialFailures,
			priorFailedHypotheses: prior,
			...(lessons ? { lessons } : {}),
			maxCandidates: this.maxCandidates,
		});

		const failurePattern = summarizeFailurePattern(initialFailures);
		for (const rawDraft of drafts.slice(0, this.maxCandidates)) {
			const resolvedTarget = rawDraft.target ?? target;
			const maxChars = ADDENDUM_LIMITS.byTarget[resolvedTarget] ?? ADDENDUM_LIMITS.maxChars;
			await evaluateCandidate(
				{ ...rawDraft, target: resolvedTarget },
				baseline,
				activeAddenda,
				failurePattern,
				maxChars,
			);
		}

		if (reports.length === 0) {
			return {
				status: "no_candidates",
				mode,
				target,
				baseline,
				candidates: reports,
				samples,
				message: "The proposer returned no candidates.",
			};
		}

		// Contrastive Compose: synthesize the strongest survivors using trajectory contrasts, then re-gate.
		const ranked = [...accepted].sort(compareAccepted);
		if (ranked.length >= 2) {
			const topTarget = ranked[0]!.draft.target;
			const sameTargetSurvivors: SurvivingCandidate[] = ranked
				.filter((r) => r.draft.target === topTarget)
				.slice(0, 3)
				.map((r) => ({
					draft: r.draft,
					results: r.results,
					passRateDelta: r.verdict.evolve.deltas.passRate,
					toolErrorDelta: r.verdict.evolve.deltas.toolErrorRate,
				}));

			if (sameTargetSurvivors.length >= 2) {
				const maxChars = (ADDENDUM_LIMITS.byTarget[topTarget] ?? ADDENDUM_LIMITS.maxChars) * 2;
				const composed = await this.composer.compose({
					target: topTarget,
					baselineResults: baselineSuite.results,
					survivors: sameTargetSurvivors,
					maxChars,
				});
				if (composed) {
					await evaluateCandidate(
						{
							target: composed.target,
							...(composed.toolName ? { toolName: composed.toolName } : {}),
							...(composed.skillName ? { skillName: composed.skillName } : {}),
							scope: "merged",
							hypothesis: composed.hypothesis,
							addendum: composed.addendum,
						},
						baseline,
						activeAddenda,
						failurePattern,
						maxChars,
					);
				}
			}
		}

		const winner = [...accepted].sort(compareAccepted)[0];
		if (!winner) {
			return {
				status: "no_accepted_candidate",
				mode,
				target,
				baseline,
				candidates: reports,
				samples,
				message: "No candidate passed the acceptance gate; the harness is unchanged.",
			};
		}

		const record = store.propose({
			requestedBy: input.requestedBy,
			tenantId: input.tenantId,
			target: winner.draft.target,
			...(winner.draft.toolName ? { toolName: winner.draft.toolName } : {}),
			...(winner.draft.skillName ? { skillName: winner.draft.skillName } : {}),
			scope: winner.draft.scope,
			hypothesis: winner.draft.hypothesis,
			addendum: winner.draft.addendum.trim(),
			baseline: { evolve: baseline.evolve, heldOut: baseline.heldOut },
			candidate: { evolve: winner.metrics.evolve, heldOut: winner.metrics.heldOut },
			gateReasons: winner.verdict.reasons,
		});
		return {
			status: "proposed",
			mode,
			target: winner.draft.target,
			baseline,
			candidates: reports,
			record,
			samples,
			message: `Candidate ${record.id} passed the gate and awaits human approval.`,
		};
	}
}

function compareAccepted(
	a: { draft: { addendum: string }; verdict: { evolve: { deltas: { passRate: number; toolErrorRate: number } }; heldOut: { deltas: { passRate: number } } } },
	b: typeof a,
): number {
	return (
		b.verdict.evolve.deltas.passRate - a.verdict.evolve.deltas.passRate ||
		a.verdict.evolve.deltas.toolErrorRate - b.verdict.evolve.deltas.toolErrorRate ||
		b.verdict.heldOut.deltas.passRate - a.verdict.heldOut.deltas.passRate ||
		a.draft.addendum.length - b.draft.addendum.length
	);
}
