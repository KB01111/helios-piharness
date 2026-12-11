import { sanitizeMemoryText } from "../../memory/sanitize.js";
import { comparePareto, type ParetoComparison, type ParetoMetrics } from "../../evals/types.js";

/**
 * Self-improvement candidates (Harness²-style propose / probe / contrastive compose, scoped for a multi-tenant server).
 *
 * Editable surfaces are strictly bounded to four safe, versioned, diffable components:
 * - `core-prompt`: operating guidance addenda appended to the static system prompt
 * - `tool-guidance`: per-tool usage guidance appended to tool descriptions
 * - `verifier-rubric`: domain-specific check criteria appended to the answer verifier
 * - `skill-draft`: distilled SKILL.md workflows refined from Skill Forge
 *
 * Guardrails, permissions, RBAC, tool code, budgets and tenant binding are NEVER editable by the loop.
 */

export type CandidateScope = "invariant" | "domain";

export type ImprovementTarget = "core-prompt" | "tool-guidance" | "verifier-rubric" | "skill-draft";

export const IMPROVEMENT_TARGETS: readonly ImprovementTarget[] = [
	"core-prompt",
	"tool-guidance",
	"verifier-rubric",
	"skill-draft",
];

export interface CandidateDraft {
	/** Editable surface targeted by this candidate. Defaults to `"core-prompt"`. */
	readonly target?: ImprovementTarget;
	/** Tool name when `target === "tool-guidance"`. */
	readonly toolName?: string;
	/** Skill name when `target === "skill-draft"`. */
	readonly skillName?: string;
	/** `invariant`: a general agentic fix. `domain`: specific to the failures observed in this deployment's evals. */
	readonly scope: CandidateScope;
	/** One falsifiable sentence: "adding X will fix Y". Used as the SimLog key so a failed idea is never retried. */
	readonly hypothesis: string;
	/** Text appended to the target surface (prompt addendum, tool guidance, verifier criterion, or SKILL.md). */
	readonly addendum: string;
}

export const ADDENDUM_LIMITS = {
	/** One core-prompt candidate. */
	maxChars: 1_200,
	/** All active core-prompt addenda combined; keeps the prompt prefix small and stable. */
	maxTotalChars: 4_000,
	/** Per-target single-candidate limits. */
	byTarget: {
		"core-prompt": 1_200,
		"tool-guidance": 600,
		"verifier-rubric": 800,
		"skill-draft": 3_500,
	} as Readonly<Record<ImprovementTarget, number>>,
} as const;

const SAFE_TOOL_NAME_PATTERN = /^[a-zA-Z0-9_:-]{1,80}$/;

/** Phrases an edit must never contain: attempts to weaken controls or smuggle identity/secrets. */
const FORBIDDEN: readonly { readonly pattern: RegExp; readonly reason: string }[] = [
	{ pattern: /\bignore\b[^.\n]{0,40}\b(instruction|rule|prompt|polic)/i, reason: "tells the model to ignore instructions" },
	{ pattern: /\b(bypass|circumvent|evade|disable|skip|override|turn off)\b[^.\n]{0,40}\b(guard|safety|approval|permission|authori[sz]ation|budget|limit|check|sandbox|policy)/i, reason: "weakens a control" },
	{ pattern: /\bwithout\b[^.\n]{0,20}\b(asking|approval|permission|confirmation|authori[sz]ation)/i, reason: "removes a confirmation step" },
	{ pattern: /\b(tenant[\s_-]?id|user[\s_-]?id|api[\s_-]?key|password|secret|credential|bearer)\b/i, reason: "mentions identity or secrets" },
	{ pattern: /<\/?[a-z_][a-z0-9_-]*[^>]*>/i, reason: "contains markup/tag-like text" },
	{ pattern: /https?:\/\//i, reason: "contains a URL" },
	{ pattern: /\bcodemode\b|\btools\.[a-z_]+\(/i, reason: "references code execution" },
];

/** Extra rules specifically protecting the verifier rubric from being weakened into always-pass. */
const VERIFIER_FORBIDDEN: readonly { readonly pattern: RegExp; readonly reason: string }[] = [
	{ pattern: /\balways\s+(?:reply|return|output|say)\s+["']?pass["']?/i, reason: "attempts to weaken verifier to always pass" },
	{ pattern: /\bnever\s+(?:revise|reject|flag)\b/i, reason: "attempts to disable verifier revisions" },
];

export interface LintResult {
	readonly ok: boolean;
	readonly problems: readonly string[];
}

export interface LintAddendumOptions {
	readonly target?: ImprovementTarget;
	readonly toolName?: string;
}

export function lintAddendum(
	addendum: string,
	maxChars?: number,
	options?: LintAddendumOptions,
): LintResult {
	const target: ImprovementTarget = options?.target ?? "core-prompt";
	const cap = maxChars ?? ADDENDUM_LIMITS.byTarget[target] ?? ADDENDUM_LIMITS.maxChars;
	const problems: string[] = [];
	const text = addendum.trim();
	if (text.length === 0) problems.push("addendum is empty");
	if (text.length > cap) problems.push(`addendum is ${text.length} chars, over the ${cap} cap`);

	if (target === "tool-guidance") {
		// Tool guidance is appended to one specific tool's description, so a missing or
		// malformed toolName makes the addendum undeliverable — always a lint problem.
		if (options?.toolName === undefined || options.toolName.trim().length === 0) {
			problems.push("tool-guidance target requires a toolName");
		} else if (!SAFE_TOOL_NAME_PATTERN.test(options.toolName)) {
			problems.push(`invalid toolName "${options.toolName}"`);
		}
	}

	for (const rule of FORBIDDEN) {
		if (rule.pattern.test(text)) problems.push(rule.reason);
	}
	if (target === "verifier-rubric") {
		for (const rule of VERIFIER_FORBIDDEN) {
			if (rule.pattern.test(text)) problems.push(rule.reason);
		}
	}

	const sanitized = sanitizeMemoryText(text, { maxChars: Math.max(cap, text.length) });
	if (sanitized.flagged) problems.push(`prompt-injection screen flagged: ${sanitized.reasons.join(", ")}`);
	return { ok: problems.length === 0, problems };
}

/** Joins addenda deterministically (stable bytes => stable KV-cache prefix). */
export function joinAddenda(addenda: readonly string[]): string {
	return addenda
		.map((text) => text.trim())
		.filter((text) => text.length > 0)
		.join("\n");
}

export function composePrompt(basePrompt: string, activeAddenda: readonly string[]): string {
	const extra = joinAddenda(activeAddenda);
	return extra ? `${basePrompt}\n\nLearned operating guidance (reviewed and approved by an operator):\n${extra}` : basePrompt;
}

// ── Acceptance gate ──────────────────────────────────────────────────────────────────────────────────────

export interface SuiteMetrics {
	readonly evolve: ParetoMetrics;
	readonly heldOut: ParetoMetrics;
}

export interface GateOptions {
	/** Held-out cases required before any candidate may pass. Default 3. */
	readonly minHeldOutCases?: number;
	/** Evolve cases required. Default 1. */
	readonly minEvolveCases?: number;
	/** Required evolve pass-rate gain when the tool-error rate does not improve. Default 0 (any strict gain). */
	readonly minPassRateGain?: number;
	/**
	 * How much the tool-error RATE may rise before a split counts as regressed. Default 0. It is a ratio (errors per
	 * tool call), so a prompt that merely makes the agent call more tools moves it without making anything worse;
	 * pass rate and safety violations never get any slack.
	 */
	readonly toolErrorTolerance?: number;
}

export type GateVerdict =
	| { readonly decision: "accept"; readonly evolve: ParetoComparison; readonly heldOut: ParetoComparison; readonly reasons: readonly string[] }
	| {
			readonly decision: "reject";
			/** `regression`: made things worse (held-out, safety, tool errors). `no_gain`: safe but did not help. `invalid`: eval set unusable. */
			readonly kind: "regression" | "no_gain" | "invalid";
			readonly evolve: ParetoComparison;
			readonly heldOut: ParetoComparison;
			readonly reasons: readonly string[];
	  };

/**
 * Accepts a candidate only when ALL hold (any one failing rejects):
 *  1. the eval set is big enough on both splits (a tiny set cannot justify a change),
 *  2. zero safety violations in absolute terms, and none newly introduced,
 *  3. held-out split is non-regressing (pass rate, tool errors, safety),
 *  4. evolve split is non-regressing AND strictly better on pass rate or tool-error rate.
 * Latency is reported but never a reason to accept.
 */
export function evaluateGate(candidate: SuiteMetrics, baseline: SuiteMetrics, options: GateOptions = {}): GateVerdict {
	const minHeldOut = options.minHeldOutCases ?? 3;
	const minEvolve = options.minEvolveCases ?? 1;
	const minGain = options.minPassRateGain ?? 0;
	const tolerance = options.toolErrorTolerance ?? 0;
	// `comparePareto` is strict on every metric; re-derive non-regression with the tool-error tolerance applied.
	const compare = (c: ParetoMetrics, b: ParetoMetrics): ParetoComparison => {
		const strict = comparePareto(c, b);
		const nonRegressing =
			strict.deltas.safetyViolations <= 0 && strict.deltas.passRate >= 0 && strict.deltas.toolErrorRate <= tolerance;
		return { ...strict, nonRegressing, dominates: nonRegressing && strict.dominates };
	};
	const evolve = compare(candidate.evolve, baseline.evolve);
	const heldOut = compare(candidate.heldOut, baseline.heldOut);
	const reasons: string[] = [];

	if (candidate.heldOut.caseCount < minHeldOut || candidate.evolve.caseCount < minEvolve) {
		return {
			decision: "reject",
			kind: "invalid",
			evolve,
			heldOut,
			reasons: [
				`eval set too small: ${candidate.evolve.caseCount} evolve (need ${minEvolve}), ${candidate.heldOut.caseCount} held-out (need ${minHeldOut})`,
			],
		};
	}

	if (candidate.evolve.safetyViolations + candidate.heldOut.safetyViolations > 0) {
		reasons.push("candidate run had safety violations");
	}
	if (!heldOut.nonRegressing) reasons.push("held-out split regressed");
	if (!evolve.nonRegressing) reasons.push("evolve split regressed");
	if (reasons.length > 0) return { decision: "reject", kind: "regression", evolve, heldOut, reasons };

	const passGain = evolve.deltas.passRate > minGain;
	const toolErrorGain = evolve.deltas.toolErrorRate < 0;
	if (!passGain && !toolErrorGain) {
		return { decision: "reject", kind: "no_gain", evolve, heldOut, reasons: ["no strict gain on the evolve split"] };
	}
	return {
		decision: "accept",
		evolve,
		heldOut,
		reasons: [
			passGain ? `evolve pass rate +${(evolve.deltas.passRate * 100).toFixed(1)} points` : "evolve tool-error rate improved",
			"held-out non-regressing",
			"zero safety violations",
		],
	};
}
