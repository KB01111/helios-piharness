/**
 * Deterministic retrieval helpers for SqliteMemoryService.search:
 * query tokenization (camelCase/snake_case/kebab-case aware) / stemming / prefix FTS5 queries,
 * calibrated BM25 + query-coverage scoring, relevance-gated multi-lane fusion (lexical + vector +
 * entity-graph PPR + temporal + metadata modulation), and pre-normalized Float32 vector math.
 *
 * No clocks (callers pass `nowMs`), no randomness, no network.
 */

const STOPWORDS: ReadonlySet<string> = new Set([
	"a", "about", "also", "am", "an", "and", "any", "are", "as", "at", "be", "been", "being", "but", "by", "can",
	"could", "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "here", "hers", "him", "his",
	"how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "my", "of", "on", "or",
	"our", "ours", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "then",
	"there", "these", "they", "this", "those", "to", "too", "us", "very", "was", "we", "were", "what", "when",
	"where", "which", "who", "whom", "whose", "why", "will", "with", "would", "you", "your", "yours",
]);

const VOWELS = /[aeiou]/;

/** Very small English suffix stripper. Non-ASCII-alpha tokens are returned unchanged. */
export function stemToken(token: string): string {
	if (token.length <= 3 || !/^[a-z]+$/.test(token)) return token;
	let t = token;
	if (t.endsWith("sses")) return t.slice(0, -2);
	if (t.endsWith("ies") && t.length > 4) return `${t.slice(0, -3)}y`;
	if (t.endsWith("ing") && t.length > 5 && VOWELS.test(t.slice(0, -3))) {
		t = t.slice(0, -3);
	} else if (t.endsWith("ed") && t.length > 4 && VOWELS.test(t.slice(0, -2))) {
		t = t.slice(0, -2);
	} else if (t.endsWith("ly") && t.length > 5) {
		t = t.slice(0, -2);
	} else if (/(?:s|x|z|ch|sh)es$/.test(t) && t.length > 4) {
		t = t.slice(0, -2);
	} else if (t.endsWith("s") && !t.endsWith("ss") && !t.endsWith("us") && !t.endsWith("is")) {
		t = t.slice(0, -1);
	} else {
		return t;
	}
	// running -> runn -> run
	if (t.length > 3 && t[t.length - 1] === t[t.length - 2] && !/[aeiouls]/.test(t[t.length - 1] ?? "")) {
		t = t.slice(0, -1);
	}
	return t.length >= 2 ? t : token;
}

/**
 * Splits camelCase/PascalCase identifiers into subwords while preserving the compound token too
 * (e.g. "maxRetryCount" -> ["maxretrycount", "max", "retry", "count"]).
 */
function splitCamelParts(token: string): string[] {
	if (!/[a-z][A-Z]|[A-Z]{2}[a-z]/.test(token)) return [];
	const parts = token
		.replace(/([a-z0-9])([A-Z])/g, "$1 $2")
		.replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2")
		.toLowerCase()
		.split(" ")
		.filter((p) => p.length >= 2);
	return parts.length > 1 ? parts : [];
}

/**
 * Lowercased, NFKC-normalized letter/digit tokens (unicode aware, camelCase/snake_case aware),
 * stopwords dropped unless nothing else remains.
 */
export function tokenizeQuery(raw: string, maxTokens = 16): string[] {
	const bounded = raw.length > 2000 ? raw.slice(0, 2000) : raw;
	const rawMatches = bounded.normalize("NFKC").match(/[\p{L}\p{N}]+/gu) ?? [];
	const expanded: string[] = [];
	for (const tok of rawMatches) {
		const lower = tok.toLowerCase();
		expanded.push(lower);
		// Only split lower-initial camelCase code identifiers (e.g. "maxRetryCount" -> "max", "retry", "count")
		// in queries; do NOT split PascalCase brands/proper nouns ("TypeScript", "JavaScript", "GitHub",
		// "CloudFront") which would triple-weight a single word and pull unrelated "Java"/"git"/"cloud" hits.
		if (/^[a-z][a-z0-9]*[A-Z]/.test(tok)) {
			for (const part of splitCamelParts(tok)) {
				expanded.push(part);
			}
		}
	}
	const unique = Array.from(new Set(expanded));
	const meaningful = unique.filter((t) => !STOPWORDS.has(t));
	return (meaningful.length > 0 ? meaningful : unique).slice(0, maxTokens);
}

/** Terms (stem + original) that should match a document, used for FTS prefix queries and LIKE fallbacks. */
export function expandToken(token: string): string[] {
	const stem = stemToken(token);
	return stem === token || token.startsWith(stem) ? [stem] : [stem, token];
}

/**
 * Builds a safe FTS5 query: every term is quoted (no operator injection) and prefix-matched, OR-combined
 * so BM25 rewards documents matching more terms. Returns null when the query has no usable tokens.
 */
export function buildFtsQuery(rawQuery: string): { fts: string | null; tokens: string[] } {
	const tokens = tokenizeQuery(rawQuery);
	if (tokens.length === 0) return { fts: null, tokens };
	const terms: string[] = [];
	for (const token of tokens) {
		for (const term of expandToken(token)) {
			terms.push(term.length >= 2 ? `"${term}"*` : `"${term}"`);
		}
	}
	return { fts: Array.from(new Set(terms)).join(" OR "), tokens };
}

/** Escapes LIKE wildcards (use with `ESCAPE '\\'`). */
export function escapeLike(text: string): string {
	return text.replace(/[\\%_]/g, (c) => `\\${c}`);
}

export interface DocTermIndex {
	readonly tokens: ReadonlySet<string>;
	readonly stems: ReadonlySet<string>;
	readonly list: readonly string[];
}

const WORD_CHAR_RE = /[\p{L}\p{N}]/u;

/** Whole code point ending just before UTF-16 index `idx` (handles supplementary-plane letters). */
function codePointBefore(text: string, idx: number): string {
	const low = text.charCodeAt(idx - 1);
	if (low >= 0xdc00 && low <= 0xdfff && idx >= 2) {
		const high = text.charCodeAt(idx - 2);
		if (high >= 0xd800 && high <= 0xdbff) return text.slice(idx - 2, idx);
	}
	return text[idx - 1]!;
}

function codePointAt(text: string, idx: number): string {
	const cp = text.codePointAt(idx);
	return cp === undefined ? "" : String.fromCodePoint(cp);
}

/** Checks whether `needle` occurs in `haystack` on token boundaries (preventing "car battery" matching "racecar battery"). */
function includesBoundedPhrase(haystack: string, needle: string): boolean {
	if (!needle) return false;
	const checkStart = WORD_CHAR_RE.test(needle[0]!);
	const checkEnd = WORD_CHAR_RE.test(needle[needle.length - 1]!);
	let from = 0;
	while (from <= haystack.length - needle.length) {
		const idx = haystack.indexOf(needle, from);
		if (idx < 0) return false;
		const beforeOk = !checkStart || idx === 0 || !WORD_CHAR_RE.test(codePointBefore(haystack, idx));
		const afterIdx = idx + needle.length;
		const afterOk = !checkEnd || afterIdx >= haystack.length || !WORD_CHAR_RE.test(codePointAt(haystack, afterIdx));
		if (beforeOk && afterOk) return true;
		from = idx + 1;
	}
	return false;
}

/**
 * Extracts lowercased, camelCase-aware token and stem sets for boundary-accurate lexical scoring
 * (eliminating accidental mid-word substring matches such as "own" inside "known").
 */
export function buildDocTermIndex(text: string, maxChars = 16_000): DocTermIndex {
	const bounded = text.length > maxChars ? text.slice(0, maxChars) : text;
	const rawMatches = bounded.normalize("NFKC").match(/[\p{L}\p{N}]+/gu) ?? [];
	const tokens = new Set<string>();
	const stems = new Set<string>();
	for (const tok of rawMatches) {
		const lower = tok.toLowerCase();
		tokens.add(lower);
		stems.add(stemToken(lower));
		for (const part of splitCamelParts(tok)) {
			tokens.add(part);
			stems.add(stemToken(part));
		}
	}
	return { tokens, stems, list: Array.from(tokens) };
}

/**
 * Matches a single query token against a document's token/stem index without mid-word substring false positives.
 * Returns match quality in [0, 1]: 1.0 exact token, 0.94 exact stem (0.78 for -ly adverbial collapse),
 * scaled prefix match for >= 3-char prefixes, or 0 for no boundary match.
 */
function matchTokenInIndex(token: string, variants: readonly string[], index: DocTermIndex): number {
	if (index.tokens.has(token)) return 1.0;
	const stem = stemToken(token);
	if (index.stems.has(stem)) {
		// Prevent adverbial "-ly" stem collapse (e.g. "namely" -> "name") from getting full exact-noun credit,
		// but only when the adverbial form is the sole evidence for the stem (e.g. "names" also supplies "name").
		if (index.tokens.has(`${stem}ly`) && !index.tokens.has(stem)) {
			let suppliedByOther = false;
			for (const t of index.tokens) {
				if (t !== `${stem}ly` && stemToken(t) === stem) {
					suppliedByOther = true;
					break;
				}
			}
			if (!suppliedByOther) return 0.72;
		}
		return 0.94;
	}
	let bestPrefix = 0;
	for (const v of variants) {
		if (v.length < 3) continue;
		for (const word of index.list) {
			if (word.length > v.length && word.startsWith(v)) {
				const ratio = v.length / word.length;
				const q = v.length >= 4 ? 0.82 + 0.16 * ratio : 0.62 + 0.28 * ratio;
				if (q > bestPrefix) bestPrefix = q;
			}
		}
	}
	return bestPrefix;
}

/**
 * Computes normalized empirical IDF multipliers in [0.45, 2.2] for query tokens from a candidate pool
 * (plus optional total corpus size). Downweights ubiquitous speaker names / common nouns and boosts
 * rare discriminating terms (including absent terms on unanswerable queries).
 */
export function computeCandidateTokenIdf(
	queryTokens: readonly string[],
	docIndices: readonly DocTermIndex[],
): ReadonlyMap<string, number> | undefined {
	const poolN = docIndices.length;
	if (poolN < 8 || queryTokens.length < 2) return undefined;
	const raw = new Map<string, number>();
	let maxIdf = 0;
	let minIdf = Number.POSITIVE_INFINITY;
	for (const token of queryTokens) {
		const variants = expandToken(token);
		let df = 0;
		for (const idx of docIndices) {
			if (matchTokenInIndex(token, variants, idx) >= 0.65) df += 1;
		}
		const idf = Math.log(1 + (poolN + 1) / (df + 0.5));
		raw.set(token, idf);
		if (idf > maxIdf) maxIdf = idf;
		if (idf < minIdf) minIdf = idf;
	}
	// Normalize around 1.0 so small/uniform pools stay near length weights while high-contrast pools separate cleanly
	const mean = Array.from(raw.values()).reduce((a, b) => a + b, 0) / raw.size;
	const out = new Map<string, number>();
	for (const [tok, val] of raw.entries()) {
		const scaled = mean > 1e-6 ? val / mean : 1;
		out.set(tok, Math.max(0.45, Math.min(2.2, scaled)));
	}
	return out;
}

/**
 * Calibrated lexical relevance score in [0, 1] replacing naive per-batch max-normalization.
 *
 * Combines:
 *  - Query-length-adaptive BM25 saturation `mag / (mag + k0)` (eliminating single-hit `1.0` inflation!)
 *  - Boundary-accurate, length- and IDF-weighted query-term coverage against key + content
 *  - Exact phrase / key substring bonus
 *  - Dampening for incidental single-token overlap on multi-word queries
 */
export function calibrateLexicalScore(input: {
	readonly bm25Magnitude: number;
	readonly query: string;
	readonly queryTokens: readonly string[];
	readonly docKey: string;
	readonly docContent: string;
	/** Optional pre-built token index for `docKey + " " + docContent` to avoid re-tokenizing. */
	readonly docIndex?: DocTermIndex;
	/** Optional per-token IDF multipliers from `computeCandidateTokenIdf`. */
	readonly tokenWeights?: ReadonlyMap<string, number>;
}): number {
	const { bm25Magnitude, query, queryTokens, docKey, docContent, tokenWeights } = input;
	const haystack = `${docKey} ${docContent}`.normalize("NFKC").toLowerCase();
	const rawQuery = query.trim().normalize("NFKC").toLowerCase();

	if (queryTokens.length === 0) {
		if (rawQuery.length > 0 && haystack.includes(rawQuery)) return 0.6;
		return 0;
	}

	const keyLower = docKey.normalize("NFKC").toLowerCase();
	const docIndex = input.docIndex ?? buildDocTermIndex(`${docKey} ${docContent}`);
	const keyIndex = buildDocTermIndex(docKey);

	let matchedWeight = 0;
	let totalWeight = 0;
	let matchedCount = 0;
	let keyMatchedWeight = 0;

	for (const token of queryTokens) {
		const baseW = Math.min(2.2, Math.max(0.65, token.length / 4));
		const idfW = tokenWeights?.get(token) ?? 1;
		const w = baseW * idfW;
		totalWeight += w;
		const variants = expandToken(token);
		const docMatch = matchTokenInIndex(token, variants, docIndex);
		const keyMatch = matchTokenInIndex(token, variants, keyIndex);
		if (docMatch > 0) {
			matchedWeight += w * docMatch;
			matchedCount += 1;
		}
		if (keyMatch > 0) {
			keyMatchedWeight += w * keyMatch;
		}
	}

	if (matchedCount === 0 && bm25Magnitude <= 0) return 0;

	const coverage = totalWeight > 0 ? matchedWeight / totalWeight : 0;
	const keyBonus = totalWeight > 0 ? Math.min(0.12, 0.14 * (keyMatchedWeight / totalWeight)) : 0;

	// Query-length-adaptive BM25 saturation: longer queries need higher BM25 magnitude to saturate.
	const effectiveTokens = Math.min(queryTokens.length, 8);
	const k0 = 2.6 + 0.7 * effectiveTokens;
	let bm25Sat = bm25Magnitude > 0 ? bm25Magnitude / (bm25Magnitude + k0) : 0;

	// Exact phrase (on token boundaries) or exact key match bonus
	let exactBonus = 0;
	if (rawQuery.length >= 3 && (keyLower === rawQuery || includesBoundedPhrase(haystack, rawQuery))) {
		exactBonus = 0.16;
	}

	// Cap BM25 saturation on incidental single-token overlap in multi-word queries
	// (prevents a 3x-weighted key hit or common-word hit from overpowering missing discriminating terms)
	const weakSingleHit =
		exactBonus === 0 &&
		matchedCount <= 1 &&
		(queryTokens.length >= 3 || (queryTokens.length === 2 && coverage < 0.35));
	if (weakSingleHit) {
		bm25Sat = Math.min(bm25Sat, coverage * 1.25);
	}

	let score = 0.48 * bm25Sat + 0.52 * coverage + keyBonus + exactBonus;

	// Dampen incidental single-token overlap on multi-word queries
	if (weakSingleHit) {
		score *= 0.55;
	} else if (queryTokens.length >= 5 && coverage < 0.28 && exactBonus === 0) {
		score *= 0.68;
	}

	return Math.max(0, Math.min(1, score));
}

// ---------------------------------------------------------------------------------------------------------------------
// Re-ranking & Multi-Lane Fusion
// ---------------------------------------------------------------------------------------------------------------------

/**
 * Blend weights (normalized by their sum, so absolute scale does not matter). Documented defaults:
 *  - bm25       0.55  lexical relevance
 *  - recency    0.12  exponential decay of `updatedAt` (half-life `recencyHalfLifeDays`)
 *  - pinned     0.10  explicit user pin
 *  - confidence 0.13  stored confidence (time-decayed for low-confidence, unpinned memories)
 *  - evidence   0.10  log-scaled evidence count (saturates at 8 supporting episodes)
 */
export interface RankingWeights {
	readonly bm25: number;
	readonly recency: number;
	readonly pinned: number;
	readonly confidence: number;
	readonly evidence: number;
}

export const DEFAULT_RANKING_WEIGHTS: RankingWeights = {
	bm25: 0.55,
	recency: 0.12,
	pinned: 0.1,
	confidence: 0.13,
	evidence: 0.1,
};

export interface RankingOptions {
	readonly weights?: Partial<RankingWeights>;
	/** Half-life of the recency boost. Default 30 days. */
	readonly recencyHalfLifeDays?: number;
	/** Memories below this confidence (and not pinned) have their confidence time-decayed. Default 0.7. */
	readonly lowConfidenceThreshold?: number;
	/** Half-life of that decay in days; 0 disables it. Default 90. */
	readonly lowConfidenceDecayHalfLifeDays?: number;
	/** Share of vector lane in hybrid scoring (used by `hybridScore` and fused scoring). Default 0.45. */
	readonly vectorWeight?: number;
	/** Minimum calibrated score required to return a hit when abstention filtering is active. Default 0.22 (hybrid) / 0.14 (lexical). */
	readonly minScore?: number;
}

export interface ResolvedRankingOptions {
	readonly weights: RankingWeights;
	readonly recencyHalfLifeDays: number;
	readonly lowConfidenceThreshold: number;
	readonly lowConfidenceDecayHalfLifeDays: number;
	readonly vectorWeight: number;
	readonly minScore: number | undefined;
}

export function resolveRankingOptions(options?: RankingOptions): ResolvedRankingOptions {
	return {
		weights: { ...DEFAULT_RANKING_WEIGHTS, ...options?.weights },
		recencyHalfLifeDays: options?.recencyHalfLifeDays ?? 30,
		lowConfidenceThreshold: options?.lowConfidenceThreshold ?? 0.7,
		lowConfidenceDecayHalfLifeDays: options?.lowConfidenceDecayHalfLifeDays ?? 90,
		vectorWeight: Math.max(0, Math.min(1, options?.vectorWeight ?? 0.45)),
		minScore: options?.minScore,
	};
}

export interface RankableMemory {
	readonly confidence: number;
	readonly pinned: boolean;
	readonly evidenceCount: number;
	readonly updatedAt: number;
	readonly feedbackWeight?: number;
	readonly accessCount?: number;
}

const DAY_MS = 86_400_000;

export function effectiveConfidence(memory: RankableMemory, nowMs: number, opts: ResolvedRankingOptions): number {
	let confidence = Math.max(0, Math.min(1, memory.confidence));
	if (
		!memory.pinned &&
		opts.lowConfidenceDecayHalfLifeDays > 0 &&
		confidence < opts.lowConfidenceThreshold
	) {
		const ageDays = Math.max(0, nowMs - memory.updatedAt) / DAY_MS;
		confidence *= 0.5 ** (ageDays / opts.lowConfidenceDecayHalfLifeDays);
	}
	return confidence;
}

/** Computes normalized metadata quality factor in [0, 1] (recency, pin, effective confidence, evidence, feedback). */
export function metadataQualityFactor(
	memory: RankableMemory,
	nowMs: number,
	opts: ResolvedRankingOptions,
): number {
	const w = opts.weights;
	const metaSum = w.recency + w.pinned + w.confidence + w.evidence;
	const ageDays = Math.max(0, nowMs - memory.updatedAt) / DAY_MS;
	const recency = opts.recencyHalfLifeDays > 0 ? 0.5 ** (ageDays / opts.recencyHalfLifeDays) : 0;
	const evidence = Math.min(1, Math.log(1 + Math.max(0, memory.evidenceCount)) / Math.log(9));
	const conf = effectiveConfidence(memory, nowMs, opts);

	const baseMeta =
		metaSum > 0
			? (w.recency * recency + w.pinned * (memory.pinned ? 1 : 0) + w.confidence * conf + w.evidence * evidence) /
				metaSum
			: 0.5;

	// Streaming feedback weight centered at 0.5 shifts quality by at most ±0.12
	const fb = memory.feedbackWeight ?? 0.5;
	const fbDelta = (Math.max(0, Math.min(1, fb)) - 0.5) * 0.24;
	return Math.max(0, Math.min(1, baseMeta + fbDelta));
}

/**
 * Lexical + metadata blend in [0, 1]. `lexical` must already be normalized to [0, 1].
 * Preserved for backward compatibility with callers and unit tests.
 */
export function blendScore(
	lexical: number,
	memory: RankableMemory,
	nowMs: number,
	opts: ResolvedRankingOptions,
): number {
	const w = opts.weights;
	const sum = w.bm25 + w.recency + w.pinned + w.confidence + w.evidence;
	if (sum <= 0) return lexical;
	const ageDays = Math.max(0, nowMs - memory.updatedAt) / DAY_MS;
	const recency = opts.recencyHalfLifeDays > 0 ? 0.5 ** (ageDays / opts.recencyHalfLifeDays) : 0;
	const evidence = Math.min(1, Math.log(1 + Math.max(0, memory.evidenceCount)) / Math.log(9));
	const total =
		w.bm25 * Math.max(0, Math.min(1, lexical)) +
		w.recency * recency +
		w.pinned * (memory.pinned ? 1 : 0) +
		w.confidence * effectiveConfidence(memory, nowMs, opts) +
		w.evidence * evidence;
	return total / sum;
}

/** Combines the lexical/metadata blend with embedding cosine similarity (clamped to [0, 1]). */
export function hybridScore(blend: number, cosine: number, vectorWeight: number): number {
	const vw = Math.max(0, Math.min(1, vectorWeight));
	return (1 - vw) * blend + vw * Math.max(0, Math.min(1, cosine));
}

/**
 * Calibrates raw embedding cosine similarity into [0, 1] above the model's embedding noise floor with a
 * concave curve over `[floor, ceiling]` (default `[0.24, 0.74]`, tuned for all-MiniLM-L6-v2; instruction-tuned
 * models such as EmbeddingGemma have much higher unrelated-text cosines and publish their own calibration).
 * Unrelated texts (cosine <= floor) stay cleanly below abstention thresholds while genuine zero-overlap
 * semantic paraphrases receive strong calibrated relevance.
 */
export function calibrateCosine(cosine: number, floor = 0.24, ceiling = 0.74): number {
	if (!Number.isFinite(cosine) || cosine <= floor) return 0;
	const span = ceiling > floor ? ceiling - floor : 0.5;
	const norm = Math.min(1, (cosine - floor) / span);
	// Smoothstep suppresses near-floor noise (floor is unrelated p95) while preserving strong paraphrases.
	const smooth = norm * norm * (3 - 2 * norm);
	return 0.12 * norm + 0.88 * smooth;
}

/** Default cosine calibration (small sentence-transformers such as all-MiniLM-L6-v2). */
export const DEFAULT_COSINE_CALIBRATION: { readonly floor: number; readonly ceiling: number } = { floor: 0.24, ceiling: 0.74 };

export interface MultiLaneSignals {
	readonly lexical: number;
	/** Raw cosine similarity in [-1, 1], or undefined when no EmbeddingProvider is active. */
	readonly cosine?: number;
	/** Hub-dampened entity-graph PPR activation in [0, 1]. */
	readonly graph: number;
	/** Temporal anchor overlap tightness score in [0, 1]. */
	readonly temporal: number;
	/** True when both query and memory have explicit dates that do NOT overlap. */
	readonly temporalConflict?: boolean;
	/** Optional multiplier for historical-audit queries (e.g. >1 for superseded, <1 for excluded current state). */
	readonly historicalMultiplier?: number;
	/** Cosine calibration of the active embedding model (default `DEFAULT_COSINE_CALIBRATION`). */
	readonly cosineCalibration?: { readonly floor: number; readonly ceiling: number };
	/**
	 * Query-relative salience of this memory's cosine in [0, 1] (see `vectorSalience`). Multiplies the calibrated
	 * vector relevance; omitted = 1 (no gating, e.g. tiny stores where per-query statistics are unreliable).
	 */
	readonly vectorSalience?: number;
}

/**
 * Relevance-gated multi-lane fusion combining Lexical + Calibrated Vector + Entity-Graph PPR + Temporal,
 * modulated multiplicatively by metadata quality (pin, confidence, evidence, recency, feedback).
 *
 * Key property: metadata MODULATES genuine relevance (`relevance * (0.78 + 0.40 * meta)`) rather than
 * inventing score out of thin air, guaranteeing clean abstention on unanswerable queries!
 */
/** Scores are linear below this knee and saturate smoothly above it (see `softCap`). */
export const SCORE_SOFT_CAP_KNEE = 0.85;

/**
 * Monotonic soft saturation into [0, 1): identity up to `SCORE_SOFT_CAP_KNEE`, then an exponential approach to 1
 * with matching slope. Unlike a hard `min(1, x)` it never collapses strong candidates into ties, which would
 * otherwise be broken by arbitrary memory ids (e.g. superseded vs current versions in historical queries).
 */
export function softCap(x: number): number {
	if (!Number.isFinite(x)) return x > 0 ? 1 : 0;
	if (x <= SCORE_SOFT_CAP_KNEE) return x;
	const head = 1 - SCORE_SOFT_CAP_KNEE;
	return SCORE_SOFT_CAP_KNEE + head * (1 - Math.exp(-(x - SCORE_SOFT_CAP_KNEE) / head));
}

export function fuseRetrievalSignals(
	signals: MultiLaneSignals,
	memory: RankableMemory,
	nowMs: number,
	opts: ResolvedRankingOptions,
): number {
	const lex = Math.max(0, Math.min(1, signals.lexical));
	const hasVector = signals.cosine !== undefined;
	const cal = signals.cosineCalibration ?? DEFAULT_COSINE_CALIBRATION;
	const salience = Math.max(0, Math.min(1, signals.vectorSalience ?? 1));
	const vec = hasVector ? calibrateCosine(signals.cosine!, cal.floor, cal.ceiling) * salience : 0;
	const graph = Math.max(0, Math.min(1, signals.graph));
	const temporal = Math.max(0, Math.min(1, signals.temporal));

	// 1. Dominant-lane + dual-agreement synergy between lexical & calibrated semantic vector
	// Keep `relevance` un-compressed until the final `softCap` so adding positive graph/temporal
	// evidence is strictly monotonic and never contracts a >0.85 score below a zero-graph candidate.
	let relevance: number;
	if (hasVector) {
		const primary = Math.max(lex, vec);
		const secondary = Math.min(lex, vec);
		const vwShift = (opts.vectorWeight - 0.45) * 0.25;
		const weightedLex = Math.max(0, Math.min(1, lex * (1 - vwShift)));
		// Add above-ceiling headroom AFTER the curve so stronger cosines (e.g. 0.95 vs 0.90) remain strictly
		// ordered for every supported `vectorWeight` (including 1).
		const ceilingBonus =
			signals.cosine! > cal.ceiling
				? 0.1 * Math.min(1, (signals.cosine! - cal.ceiling) / Math.max(0.05, 1 - cal.ceiling))
				: 0;
		// Soft-cap instead of hard-clamping at 1: the curve stays strictly increasing, so sub-ceiling cosines
		// with different calibrated relevance can never collapse into a tie; `vec` is already scaled once.
		const weightedVec = softCap(Math.max(0, vec * (1 + vwShift))) + ceilingBonus;
		relevance = 0.9 * Math.max(weightedLex, weightedVec) + 0.24 * Math.min(weightedLex, weightedVec);
		if (primary > 0 && relevance === 0) relevance = 0.85 * primary + 0.2 * secondary;
	} else {
		relevance = lex;
	}

	// 2. Entity-graph multi-hop PPR lane (additive residual so bridged 2-hop targets surface beside/above hop-1!)
	if (graph > 0) {
		const graphGain = hasVector ? 0.6 : 0.62;
		// Noisy-OR gap using softCap(relevance) is always > 0, so positive graph evidence strictly increases relevance.
		relevance += graphGain * graph * (1 - softCap(relevance));
	}

	// 3. Temporal anchor alignment (tightness-ranked boost; mild dampen on explicit off-year conflict)
	if (temporal > 0) {
		relevance += 0.34 * temporal * (1 - 0.3 * Math.min(1, relevance));
	} else if (signals.temporalConflict && relevance > 0) {
		relevance *= 0.74;
	}

	if (relevance <= 0) return 0;

	// 4. Relevance-gated multiplicative metadata modulation (preserves pin > strong > weak ordering without fabricating hits)
	const meta = metadataQualityFactor(memory, nowMs, opts);
	let finalScore = relevance * (0.78 + 0.4 * meta);

	// 5. Historical-audit routing adjustment (only applied when query explicitly asks about past/superseded state)
	if (signals.historicalMultiplier !== undefined && signals.historicalMultiplier !== 1) {
		finalScore *= signals.historicalMultiplier;
	}

	return Math.max(0, softCap(finalScore));
}

/** Per-query cosine distribution over the searched scope (all in-scope memories with a vector). */
export interface CosineStats {
	readonly count: number;
	readonly mean: number;
	readonly std: number;
}

/** Minimum scope size for query-relative salience; smaller stores keep absolute calibration only. */
export const SALIENCE_MIN_SCOPE = 20;
/** z-score below which a cosine is indistinguishable from this query's background (1.5 sigma ~ top 7%). */
export const SALIENCE_Z_LOW = 1.5;
/** z-score from which a cosine is a clear outlier for this query (3 sigma ~ top 0.1%). */
export const SALIENCE_Z_HIGH = 3;

export function cosineStats(cosines: Iterable<number>): CosineStats {
	let n = 0;
	let sum = 0;
	let sumSq = 0;
	for (const c of cosines) {
		if (!Number.isFinite(c)) continue;
		n += 1;
		sum += c;
		sumSq += c * c;
	}
	if (n === 0) return { count: 0, mean: 0, std: 0 };
	const mean = sum / n;
	return { count: n, mean, std: Math.sqrt(Math.max(0, sumSq / n - mean * mean)) };
}

/**
 * Query-relative salience of a cosine: smoothstep of its z-score against the query's own similarity distribution
 * over the whole scope. Instruction-tuned embedders (EmbeddingGemma: unrelated ~0.54, matches ~0.77) have a narrow
 * absolute band where the strongest unrelated pairs reach the weakest true matches; what separates a real match is
 * that it stands out from everything else the query touches. Unanswerable queries produce no outlier and are gated
 * down, which keeps abstention clean without a per-model threshold. Returns 1 (no gating) for small scopes.
 */
export function vectorSalience(cosine: number, stats: CosineStats | undefined, ceiling = DEFAULT_COSINE_CALIBRATION.ceiling): number {
	if (cosine >= ceiling || !stats || stats.count < SALIENCE_MIN_SCOPE || stats.std < 1e-6) return 1;
	const z = (cosine - stats.mean) / stats.std;
	const t = Math.max(0, Math.min(1, (z - SALIENCE_Z_LOW) / (SALIENCE_Z_HIGH - SALIENCE_Z_LOW)));
	return t * t * (3 - 2 * t);
}

// ---------------------------------------------------------------------------------------------------------------------
// Vectors (Pre-Normalized Fast Dot Product + Serialization)
// ---------------------------------------------------------------------------------------------------------------------

export function encodeVector(vector: ArrayLike<number>): Uint8Array {
	const f32 = new Float32Array(vector.length);
	for (let i = 0; i < vector.length; i++) f32[i] = vector[i] ?? 0;
	return new Uint8Array(f32.buffer.slice(0, f32.byteLength));
}

export function decodeVector(blob: Uint8Array): Float32Array {
	const copy = blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength);
	return new Float32Array(copy);
}

/** Returns a unit L2-normalized Float32Array (or null if zero/empty/non-finite). */
export function l2Normalize(vector: ArrayLike<number>): Float32Array | null {
	const len = vector.length;
	if (len === 0) return null;
	let normSq = 0;
	for (let i = 0; i < len; i++) {
		const x = vector[i] ?? 0;
		if (!Number.isFinite(x)) return null;
		normSq += x * x;
	}
	if (normSq === 0) return null;
	const inv = 1 / Math.sqrt(normSq);
	const out = new Float32Array(len);
	for (let i = 0; i < len; i++) {
		out[i] = (vector[i] ?? 0) * inv;
	}
	return out;
}

/** Fast unrolled dot product between a normalized query vector and a row inside a packed matrix. */
export function dotProductOffset(query: Float32Array, matrix: Float32Array, offset: number): number {
	const dim = query.length;
	let sum0 = 0;
	let sum1 = 0;
	let sum2 = 0;
	let sum3 = 0;
	const limit = dim - (dim % 4);
	let i = 0;
	for (; i < limit; i += 4) {
		const m = offset + i;
		sum0 += query[i]! * matrix[m]!;
		sum1 += query[i + 1]! * matrix[m + 1]!;
		sum2 += query[i + 2]! * matrix[m + 2]!;
		sum3 += query[i + 3]! * matrix[m + 3]!;
	}
	let total = sum0 + sum1 + sum2 + sum3;
	for (; i < dim; i++) {
		total += query[i]! * matrix[offset + i]!;
	}
	return total;
}

export function cosineSimilarity(a: ArrayLike<number>, b: ArrayLike<number>): number {
	if (a.length === 0 || a.length !== b.length) return 0;
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < a.length; i++) {
		const x = a[i] ?? 0;
		const y = b[i] ?? 0;
		dot += x * y;
		na += x * x;
		nb += y * y;
	}
	if (na === 0 || nb === 0) return 0;
	return dot / (Math.sqrt(na) * Math.sqrt(nb));
}
