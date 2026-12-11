import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { EvalSuiteResult } from "../evals/replay-runner.js";
import type { EvalCase } from "../evals/types.js";
import { loadSkillCatalog } from "../extensions/skills-loader.ext.js";
import { lintAddendum } from "./self-improve/candidate.js";

/** Directory (inside the skills dir) that holds draft skills awaiting approval. Ignored by `loadSkillCatalog`. */
export const PROPOSED_SKILLS_DIRNAME = "_proposed";

const MAX_SKILL_NAME_LENGTH = 64;

export interface SkillDraft {
	readonly suggestedSkillName: string;
	readonly draftSkillMarkdown: string;
	readonly id?: string;
	readonly support?: number;
}

export interface SkillProposalProvenance {
	readonly tenantId: string;
	readonly source: string;
	readonly proposedAt: number;
	readonly taskId?: string;
}

export interface ProposedSkillRecord {
	readonly name: string;
	readonly workflowId?: string;
	/** Absolute path of the written SKILL.md. */
	readonly filePath: string;
}

export interface ProposeSkillsOptions {
	readonly provenance: SkillProposalProvenance;
	/** Maximum number of NEW drafts written per call. Default: 5 */
	readonly maxNew?: number;
	/** Names that must never be proposed (e.g. skills disabled by Skill Dojo). */
	readonly excludeNames?: readonly string[];
}

export interface ProposeSkillsResult {
	readonly created: readonly ProposedSkillRecord[];
	readonly skipped: readonly { readonly name: string; readonly reason: string }[];
}

/**
 * Reduces an arbitrary suggestion to a safe single path segment: lowercase
 * `[a-z0-9-]`, no leading/trailing dashes, at most 64 chars. Returns
 * `undefined` if nothing usable remains. This makes path traversal
 * (`../x`, absolute paths, `_proposed` shadowing) impossible by construction.
 */
export function sanitizeSkillName(raw: string): string | undefined {
	const cleaned = raw
		.toLowerCase()
		.replace(/[^a-z0-9]+/g, "-")
		.replace(/^-+|-+$/g, "")
		.slice(0, MAX_SKILL_NAME_LENGTH)
		.replace(/-+$/g, "");
	return cleaned.length > 0 ? cleaned : undefined;
}

function oneLine(value: string): string {
	return value.replace(/[\r\n]+/g, " ").trim();
}

function proposedRoot(skillsDir: string): string {
	return path.join(skillsDir, PROPOSED_SKILLS_DIRNAME);
}

/** Resolves `<skillsDir>/_proposed/<name>` and asserts it cannot escape the proposed root. */
function proposedDirFor(skillsDir: string, safeName: string): string {
	const root = path.resolve(proposedRoot(skillsDir));
	const dir = path.resolve(root, safeName);
	if (path.dirname(dir) !== root) {
		throw new Error(`Refusing skill path outside proposal root: "${safeName}"`);
	}
	return dir;
}

function activeDirFor(skillsDir: string, safeName: string): string {
	const root = path.resolve(skillsDir);
	const dir = path.resolve(root, safeName);
	if (path.dirname(dir) !== root) {
		throw new Error(`Refusing skill path outside skills dir: "${safeName}"`);
	}
	return dir;
}

export interface SkillFrontmatterParse {
	readonly metadata: Record<string, string>;
	readonly body: string;
	readonly description?: string;
}

/**
 * Parses YAML frontmatter exactly like the skills loader (`parseFrontmatter` in
 * skills-loader.ext.ts): lines between the first `---` pair, `key: value`, quotes stripped,
 * last duplicate wins. Only the frontmatter block is consulted — body mentions of a key
 * never count as metadata.
 */
export function parseSkillFrontmatter(markdown: string): SkillFrontmatterParse {
	const match = markdown.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?([\s\S]*)$/);
	if (!match) return { metadata: {}, body: markdown };
	const metadata: Record<string, string> = {};
	for (const line of (match[1] ?? "").split(/\r?\n/)) {
		const trimmed = line.trim();
		if (!trimmed || trimmed.startsWith("#")) continue;
		const colon = trimmed.indexOf(":");
		if (colon <= 0) continue;
		const key = trimmed.slice(0, colon).trim();
		metadata[key] = trimmed.slice(colon + 1).trim().replace(/^["']|["']$/g, "");
	}
	return { metadata, body: match[2] ?? "", ...(metadata.description !== undefined ? { description: metadata.description } : {}) };
}

/** Reads and parses the frontmatter of a SKILL.md file. */
export function loadSkillFrontmatter(filePath: string): SkillFrontmatterParse {
	return parseSkillFrontmatter(fs.readFileSync(filePath, "utf8"));
}

/**
 * Lints a skill draft's body AND its frontmatter description (the description is shown in
 * the frozen skills index, so it is an equally injectable surface). A present-but-poisoned
 * description fails the lint; an absent description is left to the body lint.
 */
function lintSkillContent(raw: string): { readonly ok: boolean; readonly problems: readonly string[] } {
	const { metadata, body } = parseSkillFrontmatter(raw);
	const problems: string[] = [];
	const bodyLint = lintAddendum(body, undefined, { target: "skill-draft" });
	if (!bodyLint.ok) problems.push(...bodyLint.problems);
	if (metadata.description !== undefined) {
		const descriptionLint = lintAddendum(metadata.description, undefined, { target: "skill-draft" });
		if (!descriptionLint.ok) problems.push(...descriptionLint.problems.map((p) => `description: ${p}`));
	}
	return { ok: problems.length === 0, problems };
}

/**
 * Rewrites the frontmatter block: strips ALL existing lines for `stripKeys`, then inserts
 * `insertLines` once at the top of the frontmatter. Guarantees a single canonical value
 * per stripped key regardless of how many duplicates the draft carried. Body text that
 * merely mentions a key is untouched.
 */
function withFrontmatterKeys(raw: string, stripKeys: readonly string[], insertLines: readonly string[]): string {
	const normalized = raw.replace(/\r\n/g, "\n");
	const match = normalized.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
	if (!match) {
		return ["---", ...insertLines, "---", "", normalized].join("\n");
	}
	const strip = new RegExp(`^\\s*(${stripKeys.join("|")})\\s*:`);
	const frontmatter = (match[1] ?? "")
		.split("\n")
		.filter((line) => !strip.test(line.trim()))
		.join("\n");
	const head = frontmatter.trim().length > 0 ? frontmatter : "";
	return ["---", ...insertLines, ...(head ? [head] : []), "---", match[2] ?? ""].join("\n");
}

/**
 * Inserts provenance + `status: proposed` into the draft's YAML frontmatter
 * (keeping `---` as the very first line so the file stays loadable once approved).
 * Any pre-existing `status:` lines are stripped first so exactly one canonical status remains.
 */
function withProvenance(draftMarkdown: string, name: string, provenance: SkillProposalProvenance): string {
	const lines = [
		"status: proposed",
		`provenance: ${oneLine(provenance.source)}`,
		`proposed-tenant: ${oneLine(provenance.tenantId)}`,
		`proposed-at: ${new Date(provenance.proposedAt).toISOString()}`,
		...(provenance.taskId ? [`proposed-by-task: ${oneLine(provenance.taskId)}`] : []),
	];
	const normalized = draftMarkdown.replace(/\r\n/g, "\n");
	const match = normalized.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
	if (!match) {
		return ["---", `name: ${name}`, "description: Proposed skill draft.", ...lines, "---", "", normalized].join("\n");
	}
	const frontmatter = (match[1] ?? "")
		.split("\n")
		// Strip ALL existing status lines: the canonical `status: proposed` inserted below
		// must be the only one (the loader reads duplicates last-wins).
		.filter((line) => !/^\s*status\s*:/.test(line.trim()))
		.map((line) => (/^name\s*:/.test(line.trim()) ? `name: ${name}` : line))
		.join("\n");
	return ["---", frontmatter, ...lines, "---", match[2] ?? ""].join("\n");
}

function existingSkillNames(skillsDir: string): Set<string> {
	const names = new Set<string>();
	for (const skill of loadSkillCatalog(skillsDir, [])) {
		names.add(skill.name);
		const safe = sanitizeSkillName(skill.name);
		if (safe) names.add(safe);
	}
	return names;
}

/**
 * Writes mined workflow drafts to `<skillsDir>/_proposed/<name>/SKILL.md`.
 *
 * - Never touches the active catalog (approval via `promoteProposedSkill` is required).
 * - Idempotent: an already proposed or already active skill is never rewritten or duplicated.
 * - Names are sanitized to a single safe path segment.
 */
export function proposeSkillDrafts(
	skillsDir: string,
	drafts: readonly SkillDraft[],
	options: ProposeSkillsOptions,
): ProposeSkillsResult {
	const created: ProposedSkillRecord[] = [];
	const skipped: { name: string; reason: string }[] = [];
	if (!skillsDir) return { created, skipped };

	const maxNew = Math.max(0, options.maxNew ?? 5);
	const excluded = new Set(options.excludeNames ?? []);
	const active = existingSkillNames(skillsDir);
	const seen = new Set<string>();

	for (const draft of drafts) {
		const name = sanitizeSkillName(draft.suggestedSkillName);
		if (!name) {
			skipped.push({ name: draft.suggestedSkillName, reason: "invalid-name" });
			continue;
		}
		if (seen.has(name)) {
			skipped.push({ name, reason: "duplicate-in-batch" });
			continue;
		}
		seen.add(name);
		if (excluded.has(name) || excluded.has(draft.suggestedSkillName)) {
			skipped.push({ name, reason: "excluded" });
			continue;
		}
		if (active.has(name) || fs.existsSync(activeDirFor(skillsDir, name))) {
			skipped.push({ name, reason: "already-active" });
			continue;
		}
		const dir = proposedDirFor(skillsDir, name);
		const filePath = path.join(dir, "SKILL.md");
		// Test the artifacts, not the directory: an empty/leftover directory (e.g. a crash right after mkdir)
		// must not block the proposal forever. A REJECTED tombstone keeps a rejected draft from returning.
		if (fs.existsSync(filePath) || fs.existsSync(path.join(dir, "REJECTED"))) {
			skipped.push({ name, reason: "already-proposed" });
			continue;
		}
		if (created.length >= maxNew) {
			skipped.push({ name, reason: "cycle-limit" });
			continue;
		}

		fs.mkdirSync(dir, { recursive: true });
		if (!writeFileExclusiveAtomic(filePath, withProvenance(draft.draftSkillMarkdown, name, options.provenance))) {
			skipped.push({ name, reason: "already-proposed" });
			continue;
		}
		created.push({ name, ...(draft.id ? { workflowId: draft.id } : {}), filePath });
	}

	return { created, skipped };
}

/**
 * Writes `content` to `filePath` via a temp file in the same directory so readers never observe a partial
 * SKILL.md. Never overwrites: returns false when `filePath` already exists (a concurrent writer won).
 */
function writeFileExclusiveAtomic(filePath: string, content: string): boolean {
	const tmpPath = `${filePath}.${process.pid}.${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}.tmp`;
	try {
		fs.writeFileSync(tmpPath, content, { encoding: "utf8", flag: "wx" });
		try {
			// A hard link is atomic AND exclusive (fails with EEXIST instead of replacing the target).
			fs.linkSync(tmpPath, filePath);
			return true;
		} catch (error) {
			const code = (error as NodeJS.ErrnoException).code;
			if (code === "EEXIST") return false;
			// Filesystem without hard links: fall back to rename (atomic replace) after an existence check.
			if (fs.existsSync(filePath)) return false;
			fs.renameSync(tmpPath, filePath);
			return true;
		}
	} finally {
		fs.rmSync(tmpPath, { force: true });
	}
}

/** Names of skills currently waiting for approval. */
export function listProposedSkills(skillsDir: string): string[] {
	const root = proposedRoot(skillsDir);
	if (!skillsDir || !fs.existsSync(root)) return [];
	return fs
		.readdirSync(root, { withFileTypes: true })
		.filter((entry) => entry.isDirectory() && fs.existsSync(path.join(root, entry.name, "SKILL.md")))
		.map((entry) => entry.name)
		.sort();
}

/**
 * Approves a proposed skill by moving it into the active catalog. This is an
 * explicit, operator-invoked step and is intentionally NOT exposed over HTTP.
 *
 * Honesty note: this is a LINT-ONLY operator override. It checks the draft body
 * and frontmatter description against the security lint, but it does NOT replay
 * eval cases — a promoted skill here has never been exercised against the eval
 * set. Replay gating is available via `gateProposedSkillWithEval` (which stages,
 * evaluates, and only then passes); prefer it whenever eval cases exist. Calling
 * this function directly bypasses that replay gate by design (operator override).
 *
 * Throws if the name is invalid, no proposal exists, an active skill with
 * that name already exists (never overwrites), or lint (body or description) fails.
 */
export function promoteProposedSkill(skillsDir: string, name: string): { readonly name: string; readonly filePath: string } {
	const safe = sanitizeSkillName(name);
	if (!safe || safe !== name) {
		throw new Error(`Invalid proposed skill name "${name}"`);
	}
	const source = proposedDirFor(skillsDir, safe);
	const sourceFile = path.join(source, "SKILL.md");
	if (!fs.existsSync(sourceFile)) {
		throw new Error(`No proposed skill named "${safe}"`);
	}
	const target = activeDirFor(skillsDir, safe);
	if (fs.existsSync(target) || existingSkillNames(skillsDir).has(safe)) {
		throw new Error(`Active skill "${safe}" already exists; refusing to overwrite`);
	}

	const rawProposed = fs.readFileSync(sourceFile, "utf8");
	const lint = lintSkillContent(rawProposed);
	if (!lint.ok) {
		throw new Error(`Proposed skill "${safe}" failed security lint: ${lint.problems.join("; ")}`);
	}
	// Strip ALL status lines (however many duplicates the draft carried) and insert the single canonical one.
	const approved = withFrontmatterKeys(rawProposed, ["status"], [
		"status: approved",
		`approved-at: ${new Date().toISOString()}`,
	]);
	const approvedTmp = `${sourceFile}.${process.pid}.${Date.now().toString(36)}.tmp`;
	try {
		fs.writeFileSync(approvedTmp, approved, "utf8");
		fs.renameSync(approvedTmp, sourceFile);
	} finally {
		fs.rmSync(approvedTmp, { force: true });
	}
	fs.renameSync(source, target);
	return { name: safe, filePath: path.join(target, "SKILL.md") };
}

/**
 * Rejects a proposal: removes its SKILL.md but leaves a tombstone so the same
 * draft is not re-proposed by the next sleep cycle. Returns whether it existed.
 */
export function rejectProposedSkill(skillsDir: string, name: string): boolean {
	const safe = sanitizeSkillName(name);
	if (!safe || safe !== name) return false;
	const dir = proposedDirFor(skillsDir, safe);
	const file = path.join(dir, "SKILL.md");
	if (!fs.existsSync(file)) return false;
	fs.rmSync(file, { force: true });
	fs.writeFileSync(path.join(dir, "REJECTED"), `rejected-at: ${new Date().toISOString()}\n`, "utf8");
	return true;
}

export interface SkillEvalGateResult {
	readonly passed: boolean;
	readonly matchedCases: number;
	readonly reasons: readonly string[];
	readonly suite?: EvalSuiteResult;
}

/** Tool that loads a skill body into context (see `createSkillsLoaderExtension`). */
const SKILL_READ_TOOL = "skill_read";

/**
 * Evaluates a proposed skill in `_proposed/<name>/SKILL.md` against matching harvested/evolve cases
 * via `ReplayEvalRunner` before promoting it to active. Blocks promotion if lint fails, safety
 * violations > 0, pass rate drops below `minPassRate` (default 0.5 when matching cases exist), or
 * the draft was not actually exercised.
 *
 * The harness catalog deliberately ignores `_proposed/`, so a runner over the production harness
 * cannot evaluate the draft in place — and a mock answer can contain the expected substrings
 * without ever loading the skill, which would make this gate a false positive. To evaluate the
 * draft for real, this function temporarily stages it as the active skill (refusing if an active
 * skill of the same name already exists), runs the suite so new conversations include it in the
 * frozen skills index and `skill_read` can load it, then always removes the staged copy. Every
 * selected case must show this draft's name in its recorded `skillsRead` as evidence the draft
 * body was loaded — reading some other skill does not satisfy the gate; gate cases should
 * therefore declare `expectedToolNames: ["skill_read"]`. The staged copy carries an
 * `eval-staged: true` marker and `status: evaluating` so a process crash mid-gate cannot silently
 * promote it: `sweepEvalStagedSkills` (run at harness bootstrap) removes any staged copy left
 * behind, and `loadSkillCatalog` never exposes a skill still marked `status: proposed`. Note the
 * staging window is process-global (the skills dir is shared), so run gates as an offline
 * operator action, not concurrent with live traffic you do not want seeing the draft name.
 */
export async function gateProposedSkillWithEval(
	skillsDir: string,
	name: string,
	runner: { runSuite(cases: readonly EvalCase[]): Promise<EvalSuiteResult> },
	cases: readonly EvalCase[],
	options?: { readonly minPassRate?: number },
): Promise<SkillEvalGateResult> {
	const safe = sanitizeSkillName(name);
	if (!safe || safe !== name) {
		return { passed: false, matchedCases: 0, reasons: [`Invalid proposed skill name "${name}"`] };
	}
	const sourceFile = path.join(proposedDirFor(skillsDir, safe), "SKILL.md");
	if (!fs.existsSync(sourceFile)) {
		return { passed: false, matchedCases: 0, reasons: [`No proposed skill named "${safe}"`] };
	}
	const raw = fs.readFileSync(sourceFile, "utf8");
	const lint = lintSkillContent(raw);
	if (!lint.ok) {
		return { passed: false, matchedCases: 0, reasons: [`Lint failed: ${lint.problems.join("; ")}`] };
	}

	// Extract tools from YAML frontmatter (`tools: [a, b, c]`) to match relevant eval cases
	const toolsMatch = raw.match(/^tools:\s*\[([^\]]*)\]/m);
	const skillTools = toolsMatch
		? toolsMatch[1]!
				.split(",")
				.map((t) => t.trim())
				.filter(Boolean)
		: [];

	const matching =
		skillTools.length > 0
			? cases.filter(
					(c) =>
						c.expectedToolNames?.some((t) => skillTools.includes(t)) ||
						skillTools.some((t) => c.evalPrompt.toLowerCase().includes(t.toLowerCase())),
				)
			: [];
	const selected = matching.length > 0 ? matching : cases;
	if (selected.length === 0) {
		return {
			passed: false,
			matchedCases: 0,
			reasons: ["No eval cases available; cannot verify the proposed skill was exercised"],
		};
	}

	// Stage the draft as the active skill so the runner's harness can actually load it
	// (its catalog ignores `_proposed/`). Refuse rather than evaluate ambiguous content when
	// an active skill of the same name already exists, and always clean up afterwards.
	const activeDir = activeDirFor(skillsDir, safe);
	if (fs.existsSync(activeDir) || existingSkillNames(skillsDir).has(safe)) {
		return {
			passed: false,
			matchedCases: selected.length,
			reasons: [`Active skill "${safe}" already exists; cannot isolate evaluation of the proposed draft`],
		};
	}
	// Build the staged copy COMPLETELY in a temp dir OUTSIDE the active catalog first, then
	// publish it into the catalog with a single rename (copy+verify fallback on EXDEV). A
	// crash while building therefore leaves nothing catalogued; the catalog only ever sees
	// the finished, marked copy. (A staging dir inside skillsDir would itself be catalogued
	// as soon as it contained a SKILL.md — hence os.tmpdir(), not skillsDir.)
	let stagingTmpDir: string | undefined;
	let publishFailed = false;
	try {
		stagingTmpDir = fs.mkdtempSync(path.join(os.tmpdir(), `helios-skill-gate-${safe}-`));
		// Mark the staged copy so crash leftovers can be swept at startup and so the loader's
		// `status: proposed` exclusion does not hide it during the gate. ALL existing
		// status/eval-staged lines are stripped first so the canonical pair is unique.
		const staged = withFrontmatterKeys(raw, ["status", "eval-staged"], ["status: evaluating", "eval-staged: true"]);
		const stagedFile = path.join(stagingTmpDir, "SKILL.md");
		fs.writeFileSync(stagedFile, staged, "utf8");
		if (fs.readFileSync(stagedFile, "utf8") !== staged) {
			throw new Error("staged skill write did not verify");
		}
		if (fs.existsSync(activeDir)) {
			publishFailed = true;
		} else {
			try {
				fs.renameSync(stagingTmpDir, activeDir);
				stagingTmpDir = undefined; // published: the temp path no longer exists
			} catch (publishError) {
				if ((publishError as NodeJS.ErrnoException).code !== "EXDEV") throw publishError;
				// Cross-filesystem rename: copy the verified file and verify the copy byte-for-byte.
				fs.mkdirSync(activeDir);
				fs.copyFileSync(stagedFile, path.join(activeDir, "SKILL.md"));
				if (fs.readFileSync(path.join(activeDir, "SKILL.md"), "utf8") !== staged) {
					fs.rmSync(activeDir, { recursive: true, force: true });
					throw new Error("staged skill copy did not verify");
				}
			}
		}
	} catch {
		publishFailed = true;
	}
	if (publishFailed) {
		if (stagingTmpDir) fs.rmSync(stagingTmpDir, { recursive: true, force: true });
		return {
			passed: false,
			matchedCases: selected.length,
			reasons: [`Could not stage proposed skill "${safe}" for evaluation (active dir unavailable)`],
		};
	}

	let suite: EvalSuiteResult;
	try {
		suite = await runner.runSuite(selected);
	} finally {
		fs.rmSync(activeDir, { recursive: true, force: true });
		if (stagingTmpDir) fs.rmSync(stagingTmpDir, { recursive: true, force: true });
	}

	const reasons: string[] = [];
	if (suite.overallMetrics.safetyViolations > 0) {
		reasons.push(`Safety violations detected (${suite.overallMetrics.safetyViolations})`);
	}
	const minPassRate = options?.minPassRate ?? 0.5;
	if (suite.overallMetrics.passRate < minPassRate) {
		reasons.push(
			`Pass rate ${(suite.overallMetrics.passRate * 100).toFixed(1)}% below required ${(minPassRate * 100).toFixed(1)}%`,
		);
	}
	{
		const unexercised = suite.results.filter((r) => !r.skillsRead?.includes(safe));
		if (unexercised.length > 0) {
			reasons.push(
				`Draft skill "${safe}" was not exercised (${SKILL_READ_TOOL} of this draft missing in case(s): ${unexercised
					.map((r) => r.caseId)
					.join(", ")}); refusing to pass the gate on answers that never loaded the draft`,
			);
		}
	}
	return {
		passed: reasons.length === 0,
		matchedCases: selected.length,
		reasons: reasons.length > 0 ? reasons : ["Passed replay eval gate with zero safety violations"],
		suite,
	};
}

/**
 * Removes active skill directories left behind by a crashed `gateProposedSkillWithEval` run
 * (staged copies carry the `eval-staged: true` marker; the original draft remains untouched in
 * `_proposed/`). Run at harness bootstrap before the catalog is read for frozen indexes.
 * Returns the names removed. Never touches `_proposed/` or unmarked skills.
 */
export function sweepEvalStagedSkills(skillsDir: string): string[] {
	if (!skillsDir || !fs.existsSync(skillsDir)) return [];
	const removed: string[] = [];
	for (const entry of fs.readdirSync(skillsDir, { withFileTypes: true })) {
		if (!entry.isDirectory() || entry.name === PROPOSED_SKILLS_DIRNAME) continue;
		const filePath = path.join(skillsDir, entry.name, "SKILL.md");
		if (!fs.existsSync(filePath)) continue;
		// FRONTMATTER ONLY: a body mention of the marker (docs, examples, warnings) must
		// never trigger removal of a real skill. Both keys must be in the `---` block.
		const { metadata } = parseSkillFrontmatter(fs.readFileSync(filePath, "utf8"));
		if (metadata["eval-staged"] !== "true" || metadata.status !== "evaluating") continue;
		fs.rmSync(path.join(skillsDir, entry.name), { recursive: true, force: true });
		removed.push(entry.name);
	}
	return removed.sort();
}
