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
import { candidateDestinationKey, ContrastiveComposer, type SurvivingCandidate } from "./composer.js";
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
	/** Tenant of the run being probed, so probe factories can filter tenant-scoped actives (record tenant === this or "*"). */
	readonly tenantId?: string;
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
	| { readonly status: "target_rejected"; readonly reason: string }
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

/** Merges per-case results across probe samples: passed only if every sample passed; failures are the deduped union. */
export function mergeSampleResults(samples: readonly (readonly EvalCaseResult[])[]): EvalCaseResult[] {
	const byCase = new Map<string, EvalCaseResult[]>();
	const order: string[] = [];
	for (const results of samples) {
		for (const r of results) {
			const list = byCase.get(r.caseId);
			if (list) list.push(r);
			else {
				byCase.set(r.caseId, [r]);
				order.push(r.caseId);
			}
		}
	}
	return order.map((caseId) => {
		const group = byCase.get(caseId)!;
		const first = group[0]!;
		const failures: string[] = [];
		for (const r of group) {
			for (const f of r.failures) if (!failures.includes(f)) failures.push(f);
		}
		const passed = group.length === samples.length && group.every((r) => r.passed);
		return { ...first, passed, failures };
	});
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
		tenantId?: string,
	): Promise<EvalSuiteResult> {
		const samples = Math.max(1, Math.floor(this.options.samples ?? 1));
		// Always forward the run tenant (even for baseline/core-prompt probes, which carry no
		// surface override) so probe factories filter tenant-scoped actives per run tenant.
		const effectiveSurface: ProbeSurfaceOverride | undefined = surface
			? { ...surface, ...(tenantId ? { tenantId } : {}) }
			: tenantId
				? { target: "core-prompt", addendum: "", tenantId }
				: undefined;
		const suites: EvalSuiteResult[] = [];
		for (let i = 0; i < samples; i++) {
			const handle = await this.options.probeFactory(prompt, effectiveSurface);
			try {
				suites.push(await handle.runner.runSuite(cases));
			} finally {
				await handle.close().catch(() => undefined);
			}
		}
		if (suites.length === 1) return suites[0]!;
		return {
			// Merge per-case results across samples: a case only counts as passed when EVERY
			// sample passed it, and failures are the union across samples. Returning only the
			// first sample's results would hide flaky failures from failure extraction and
			// from the sequential stopping condition.
			results: mergeSampleResults(suites.map((s) => s.results)),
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
		// RAW requested target (before the core-prompt default): when the operator/scheduler
		// asked for a specific surface, drafts for any other surface must be rejected at admission.
		const explicitTarget: ImprovementTarget | undefined = input.target;
		const target: ImprovementTarget = input.target ?? SELF_IMPROVE_TARGET;
		// Snapshot once at run start and thread into store.propose, so the record's baseline
		// active set is the set this run was actually measured on top of.
		const baselineActiveIdsAtRunStart = store.activeIds();
		const samples = Math.max(1, Math.floor(this.options.samples ?? 1));
		const activeAddenda = store.activeAddenda({ target: "core-prompt", tenantId: input.tenantId });
		const currentPrompt = composePrompt(basePrompt, activeAddenda);

		const baselineSuite = await this.probe(currentPrompt, input.cases, undefined, input.tenantId);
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
			/** Failure pattern this candidate was measured against; persisted on the record for rollback lessons. */
			failurePattern: string;
		};
		const accepted: AcceptedEntry[] = [];

		const evaluateCandidate = async (
			draft: EvaluableDraft,
			compareBaseline: SuiteMetrics,
			carriedAddenda: readonly string[],
			failurePattern: string,
			maxChars: number,
		): Promise<AcceptedEntry | undefined> => {
			// Explicit-target admission (both modes, all proposers incl. custom ones): a draft
			// aimed at a different surface than the raw requested target is rejected outright —
			// never probed, never recorded. (FastModelProposer already overrides to the requested
			// target, so this is the backstop for custom proposers.)
			if (explicitTarget && draft.target !== explicitTarget) {
				reports.push({
					target: draft.target,
					scope: draft.scope,
					hypothesis: draft.hypothesis,
					outcome: {
						status: "target_rejected",
						reason: `draft targets "${draft.target}" but the run explicitly requested "${explicitTarget}"`,
					},
				});
				return undefined;
			}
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
					suite = await this.probe(probePrompt, input.cases, undefined, input.tenantId);
				} else {
					const probePrompt = composePrompt(basePrompt, carriedAddenda);
					suite = await this.probe(
						probePrompt,
						input.cases,
						{
							target: draft.target,
							...(draft.toolName ? { toolName: draft.toolName } : {}),
							...(draft.skillName ? { skillName: draft.skillName } : {}),
							addendum: draft.addendum,
						},
						input.tenantId,
					);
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
				const entry: AcceptedEntry = { draft, metrics, results: suite.results, verdict, failurePattern };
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
			// Target of the winners carried forward so far (core-prompt carries are the only
			// ones that continue the loop; a later winner for another surface must not be
			// stored under the combined-probe scores — see the target-change break below).
			let carriedWinnerTarget: ImprovementTarget | undefined;
			// The run-wide candidate budget is shared across steps, not refreshed per step.
			let remainingCandidates = this.maxCandidates;

			for (let step = 0; step < steps; step++) {
				if (remainingCandidates <= 0) break;
				const stepFailures = this.extractFailures(stepBaselineSuite, input.cases);
				if (stepFailures.length === 0) break;
				const lessons = lessonLedger?.getRelevantLessons(input.tenantId, target);
				const stepDrafts = (
					await proposer.propose({
						...(explicitTarget ? { target: explicitTarget } : {}),
						currentPrompt: composePrompt(basePrompt, carriedAddenda),
						failures: stepFailures,
						priorFailedHypotheses: [...prior, ...seen],
						...(lessons ? { lessons } : {}),
						maxCandidates: remainingCandidates,
					})
				).slice(0, remainingCandidates);
				if (stepDrafts.length === 0) break;

				const stepAccepted: AcceptedEntry[] = [];
				const failurePattern = summarizeFailurePattern(stepFailures);
				let probedThisStep = 0;
				for (const rawDraft of stepDrafts) {
					const resolvedTarget = rawDraft.target ?? target;
					const ev: EvaluableDraft = {
						...rawDraft,
						target: resolvedTarget,
					};
					const maxChars = ADDENDUM_LIMITS.byTarget[resolvedTarget] ?? ADDENDUM_LIMITS.maxChars;
					probedThisStep += 1;
					const res = await evaluateCandidate(ev, stepBaseline, carriedAddenda, failurePattern, maxChars);
					if (res) stepAccepted.push(res);
				}
				remainingCandidates -= probedThisStep;

				const stepWinner = [...stepAccepted].sort(compareAccepted)[0];
				if (!stepWinner) break;

				// Target-change carry: if this winner's target differs from the carried winners'
				// target, its metrics came from a combined probe (carried prompt + this surface)
				// and must not be stored as a single-target record. Properly re-probing it
				// standalone against the original baseline would be heavy; stopping here and
				// keeping the earlier bestOverall is the safe, acceptable behaviour.
				if (
					(bestOverall && stepWinner.draft.target !== bestOverall.draft.target) ||
					(carriedWinnerTarget && stepWinner.draft.target !== carriedWinnerTarget)
				) {
					break;
				}

				// Carry winning refinement forward into the next sequential step
				if (stepWinner.draft.target === "core-prompt") {
					const combinedAddendum = [...carriedAddenda.slice(activeAddenda.length), stepWinner.draft.addendum]
						.join("\n")
						.trim();
					// Cumulative lint at the merged cap (2x single cap, as approve() applies)
					// BEFORE retaining the winner: an over-cap cumulative text keeps the
					// previous bestOverall and stops the loop instead of being stored.
					const cumulativeCap = (ADDENDUM_LIMITS.byTarget["core-prompt"] ?? ADDENDUM_LIMITS.maxChars) * 2;
					const cumulativeLint = lintAddendum(combinedAddendum, cumulativeCap, { target: "core-prompt" });
					if (!cumulativeLint.ok) break;
					carriedAddenda = [...carriedAddenda, stepWinner.draft.addendum];
					carriedWinnerTarget = "core-prompt";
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
							failurePattern: stepWinner.failurePattern,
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
				lessonFailurePattern: winner.failurePattern,
				baselineActiveIds: baselineActiveIdsAtRunStart,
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
			...(explicitTarget ? { target: explicitTarget } : {}),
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
			// Group by full destination (target + tool/skill), not target alone: guidance for
			// two different tools must never be merged into one tool's description.
			const topDestination = candidateDestinationKey(ranked[0]!.draft, topTarget);
			const sameTargetSurvivors: SurvivingCandidate[] = ranked
				.filter((r) => candidateDestinationKey(r.draft, topTarget) === topDestination)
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
			lessonFailurePattern: winner.failurePattern,
			baselineActiveIds: baselineActiveIdsAtRunStart,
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
