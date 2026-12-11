/**
 * Outbound dependency-injection contracts for the harness.
 *
 * Zero Pi Durable / Pi AI / Chord types may appear here so embedding apps
 * can supply their own storage, memory, artifact, or model implementations,
 * or mount an MCP adapter over MemoryService later.
 */

export type MemoryKind = "fact" | "preference" | "procedure" | "constraint" | "episodic";

export type MemoryStatus = "active" | "superseded" | "deleted";

export interface LongTermMemory {
	readonly id: string;
	readonly tenantId: string;
	readonly userId: string;
	readonly kind: MemoryKind;
	readonly key: string;
	readonly content: string;
	readonly confidence: number;
	readonly pinned: boolean;
	readonly status: MemoryStatus;
	readonly supersededById?: string;
	readonly evidenceCount: number;
	readonly distinctConversations: number;
	readonly sourceConversationId?: string;
	readonly createdAt: number;
	readonly updatedAt: number;
	/** Bi-temporal valid-time start (ms epoch). Defaults to `createdAt`. */
	readonly validFrom?: number;
	/** Bi-temporal valid-time end (ms epoch). Set when superseded. */
	readonly validUntil?: number;
	/** Number of times this memory was returned in search/retrieval. */
	readonly accessCount?: number;
	/** Last retrieval timestamp (ms epoch). */
	readonly lastAccessedAt?: number;
	/** Streaming utility feedback weight in [0, 1] (default 0.5). */
	readonly feedbackWeight?: number;
}

export interface ToolTraceItem {
	readonly callId: string;
	readonly toolName: string;
	readonly argumentsJson: string;
	readonly isError: boolean;
	readonly diagnosticCodes: readonly string[];
	readonly durationMs?: number;
	/**
	 * Optional model-visible result text (output text and/or diagnostic messages, e.g. "Tool call blocked: Authorization denied ...").
	 * Used by friction detection to recognise guard blocks even when no `blocked` diagnostic code was captured.
	 */
	readonly resultText?: string;
}

export type FrictionSignalKind =
	| "tool_error"
	| "repeated_tool_call"
	| "auth_blocked"
	| "output_truncated"
	| "user_correction"
	| "high_turn_count"
	| "user_repetition"
	| "abandoned_tool_loop"
	| "slow_run"
	| "verifier_revised"
	| "run_terminated";

export interface FrictionSignal {
	readonly kind: FrictionSignalKind;
	readonly severity: "low" | "medium" | "high";
	readonly detail: string;
	readonly toolName?: string;
}

export interface MidTermEpisode {
	readonly id: string;
	readonly tenantId: string;
	readonly userId: string;
	readonly conversationId: string;
	readonly runId: string;
	readonly userMessage: string;
	readonly assistantSummary: string;
	readonly toolTrace: readonly ToolTraceItem[];
	readonly frictionSignals: readonly FrictionSignal[];
	readonly frictionScore: number;
	readonly consolidated: boolean;
	readonly createdAt: number;
}

export interface MemorySearchResult {
	readonly memory: LongTermMemory;
	/** Ordering key: LOWER is better (negated blended relevance score). */
	readonly rank: number;
	readonly snippet: string;
	/** Blended relevance score in roughly [0, 1] (higher is better). Present when produced by the re-ranker. */
	readonly score?: number;
	/** Whether this hit came from consolidated long-term memory or a recent unconsolidated episode. */
	readonly source?: "memory" | "episode";
	/** Per-lane signal breakdown for observability & debugging. */
	readonly matchSignals?: {
		readonly lexical?: number;
		readonly vector?: number;
		readonly graph?: number;
		readonly temporal?: number;
		/** Cross-encoder answer relevance in [0, 1] when a reranker scored this result. */
		readonly rerank?: number;
	};
}

/**
 * Optional, injected text-embedding provider for hybrid (lexical + vector) memory retrieval.
 * The harness never performs network calls itself; embedding apps supply an implementation.
 */
export interface EmbeddingProvider {
	/** Stable model identifier. Stored with vectors; vectors from a different model id are ignored. */
	readonly model: string;
	/**
	 * Optional cosine calibration of this model's embedding space: `floor` ~ similarity of unrelated texts,
	 * `ceiling` ~ similarity of close paraphrases. Retrieval maps cosine onto relevance over `[floor, ceiling]`;
	 * without it a conservative default tuned for small sentence-transformers (floor 0.24, ceiling 0.74) is used.
	 */
	readonly similarity?: { readonly floor: number; readonly ceiling: number };
	/**
	 * `inputType` tells asymmetric (instruction-tuned) models whether the texts are search queries or stored
	 * documents. Memory search embeds queries and documents in separate calls. Providers may ignore it.
	 */
	embed(
		texts: readonly string[],
		options?: { readonly signal?: AbortSignal; readonly inputType?: "query" | "document" },
	): Promise<ReadonlyArray<ArrayLike<number>>>;
}

/**
 * Optional cross-encoder reranker. Unlike an embedding (which scores how *similar* two texts are), a reranker
 * reads query and document together and scores whether the document *answers* the query.
 */
export interface Reranker {
	/** Stable model identifier. */
	readonly model: string;
	/**
	 * Probability-like relevance below which a document does not answer the query (measured by the reranker's
	 * self-test). Memory search treats candidates under it as non-answers, which is what makes abstention work.
	 */
	readonly answerThreshold?: number;
	/** Relevance in [0, 1] for each document, in input order. */
	rerank(query: string, documents: readonly string[], options?: { readonly signal?: AbortSignal }): Promise<readonly number[]>;
}

export type MemoryMutationOp =
	| {
			readonly op: "ADD";
			readonly key: string;
			readonly kind: MemoryKind;
			readonly content: string;
			readonly confidence: number;
			readonly pinned?: boolean;
			readonly evidenceCount?: number;
			readonly distinctConversations?: number;
			readonly sourceConversationId?: string;
			/** Episodes supporting this memory; recorded in an evidence ledger so re-applying is idempotent. */
			readonly evidenceEpisodeIds?: readonly string[];
	  }
	| {
			readonly op: "UPDATE";
			readonly targetId: string;
			readonly content: string;
			readonly confidence: number;
			readonly evidenceCountDelta?: number;
			readonly distinctConversationsDelta?: number;
			/**
			 * Episodes supporting this update. When set, evidence is counted once per not-yet-recorded
			 * episode id (idempotent re-apply) instead of using `evidenceCountDelta`.
			 */
			readonly evidenceEpisodeIds?: readonly string[];
	  }
	| {
			readonly op: "SUPERSEDE";
			readonly targetId: string;
			readonly key: string;
			readonly kind: MemoryKind;
			readonly content: string;
			readonly confidence: number;
			readonly reason?: string;
			readonly sourceConversationId?: string;
			readonly evidenceEpisodeIds?: readonly string[];
	  }
	| {
			readonly op: "NOOP";
			readonly reason?: string;
	  };

/** A (tenant, user) scope that has episodes awaiting consolidation. */
export interface PendingEpisodeScope {
	readonly tenantId: string;
	readonly userId: string;
	readonly pendingCount: number;
	readonly latestEpisodeAt: number;
	/** Conversations with pending episodes, most recent first (a sleep cycle can be hosted by any of them). */
	readonly conversationIds: readonly string[];
}

export interface MemoryService {
	/**
	 * Optional: enumerate scopes with unconsolidated episodes (used by the SleepCycleScheduler).
	 * Implementations that cannot enumerate may omit it; the scheduler then stays idle.
	 */
	listTenantsWithPendingEpisodes?(options?: {
		readonly limit?: number;
		readonly minEpisodes?: number;
	}): Promise<PendingEpisodeScope[]>;

	/**
	 * Optional: embed memories that lack a fresh vector (hybrid retrieval). Called by the sleep cycle after
	 * consolidation so new memories are embedded off the request path. Returns the number of vectors written.
	 */
	backfillEmbeddings?(tenantId: string, userId: string, options?: { readonly limit?: number }): Promise<number>;

	recordEpisode(
		episode: Omit<MidTermEpisode, "id" | "consolidated" | "createdAt"> & { readonly createdAt?: number },
	): Promise<MidTermEpisode>;
	listUnconsolidatedEpisodes(tenantId: string, userId: string, limit?: number): Promise<MidTermEpisode[]>;
	listEpisodes(tenantId: string, userId: string, limit?: number): Promise<MidTermEpisode[]>;
	markEpisodesConsolidated(episodeIds: readonly string[]): Promise<void>;

	search(
		tenantId: string,
		userId: string,
		query: string,
		options?: {
			readonly limit?: number;
			readonly includeSuperseded?: boolean;
			readonly kind?: MemoryKind;
			/** Include recent unconsolidated mid-term episodes alongside long-term memory. Default false. */
			readonly includeEpisodes?: boolean;
			/** Enable entity-graph multi-hop PPR retrieval lane. Default true. */
			readonly useGraph?: boolean;
			/** Temporal anchor alignment and historical-audit routing. Default "auto". */
			readonly temporalMode?: "auto" | "off";
			/** Minimum calibrated relevance score required to return a hit (0 disables abstention filtering). */
			readonly minScore?: number;
			/** Rerank the top candidates with the configured cross-encoder (default true when one is configured). */
			readonly rerank?: boolean;
		},
	): Promise<MemorySearchResult[]>;

	/**
	 * Optional: apply streaming utility feedback (`w' = clamp(w + alpha * (rating - w), 0, 1)`)
	 * to retrieved memories (rating in [0, 1], alpha in (0, 1]). Returns number of rows updated.
	 * When `options.runId` is supplied, updates are deduplicated and idempotent on task replay.
	 */
	applyFeedback?(
		tenantId: string,
		userId: string,
		memoryIds: readonly string[],
		rating: number,
		alpha?: number,
		options?: { readonly conversationId?: string; readonly runId?: string },
	): Promise<number>;

	/** Optional: record memory retrieval access timestamps/counts for utility tracking. */
	recordAccess?(tenantId: string, userId: string, memoryIds: readonly string[]): Promise<void>;

	getCoreMemory(tenantId: string, userId: string, limit?: number): Promise<LongTermMemory[]>;
	getMemoryById(tenantId: string, userId: string, id: string): Promise<LongTermMemory | undefined>;
	listMemories(
		tenantId: string,
		userId: string,
		options?: {
			readonly includeSuperseded?: boolean;
			readonly includeDeleted?: boolean;
			readonly kind?: MemoryKind;
			readonly limit?: number;
		},
	): Promise<LongTermMemory[]>;

	pinMemory(
		tenantId: string,
		userId: string,
		input: {
			readonly key: string;
			readonly content: string;
			readonly kind?: MemoryKind;
			readonly confidence?: number;
			readonly sourceConversationId?: string;
		},
	): Promise<LongTermMemory>;

	applyMemoryMutation(tenantId: string, userId: string, op: MemoryMutationOp): Promise<LongTermMemory | null>;
	forgetMemory(tenantId: string, userId: string, memoryId: string): Promise<boolean>;

	/**
	 * Optional: atomically apply a batch of consolidation mutations AND mark the supporting episodes
	 * consolidated in ONE transaction (all-or-nothing). Episodes already consolidated are skipped, so
	 * re-running after a crash is a no-op (`applied: false`). A `targetId` of `batch:<n>` refers to the
	 * memory produced by op index `n` of the same batch. `results[i]` is the memory produced by `ops[i]`.
	 */
	applyConsolidation?(
		tenantId: string,
		userId: string,
		input: { readonly ops: readonly MemoryMutationOp[]; readonly episodeIds: readonly string[] },
	): Promise<{ readonly applied: boolean; readonly results: ReadonlyArray<LongTermMemory | null> }>;
}

export interface ArtifactMetadata {
	readonly id: string;
	readonly tenantId: string;
	readonly userId: string;
	readonly contentType: string;
	readonly byteLength: number;
	readonly sourceTool?: string;
	readonly conversationId?: string;
	readonly createdAt: number;
}

export interface ArtifactReadResult {
	readonly metadata: ArtifactMetadata;
	readonly chunk: string;
	readonly offset: number;
	readonly limit: number;
	readonly totalBytes: number;
	readonly truncated: boolean;
}

export interface ArtifactStore {
	put(
		tenantId: string,
		userId: string,
		content: string,
		meta?: {
			readonly contentType?: string;
			readonly sourceTool?: string;
			readonly conversationId?: string;
		},
	): Promise<ArtifactMetadata>;

	get(
		tenantId: string,
		userId: string,
		artifactId: string,
		range?: {
			readonly offset?: number;
			readonly limit?: number;
		},
	): Promise<ArtifactReadResult | undefined>;

	delete(tenantId: string, userId: string, artifactId: string): Promise<boolean>;
}

export interface ToolInvocationMetric {
	readonly tenantId: string;
	readonly userId: string;
	readonly conversationId: string;
	readonly callId: string;
	readonly toolName: string;
	readonly skillName?: string;
	readonly isError: boolean;
	readonly diagnosticCode?: string;
	readonly durationMs?: number;
	readonly createdAt: number;
}

export interface RunTelemetryRecord {
	readonly tenantId: string;
	readonly userId: string;
	readonly conversationId: string;
	readonly runId: string;
	readonly toolNames: readonly string[];
	readonly frictionScore: number;
	readonly frictionKinds: readonly FrictionSignalKind[];
	readonly createdAt: number;
}

export interface SkillRunOutcomeRecord {
	readonly tenantId: string;
	readonly conversationId: string;
	readonly runId: string;
	readonly skillName: string;
	readonly degraded: boolean;
	readonly frictionScore: number;
	readonly reason?: string;
	readonly durationMs?: number;
	readonly createdAt: number;
}

export interface SkillHealthMetric {
	readonly tenantId: string;
	readonly name: string;
	readonly kind: "tool" | "skill";
	readonly calls: number;
	readonly successes: number;
	readonly errors: number;
	readonly errorRate: number;
	readonly avgDurationMs: number;
	readonly lastUsedAt: number;
	readonly disabled: boolean;
	readonly disabledReason?: string;
	/** Run-level outcome attribution counters (populated for skills tracked via `recordSkillRunOutcome`). */
	readonly runCalls?: number;
	readonly runSuccesses?: number;
	readonly runErrors?: number;
	readonly runErrorRate?: number;
}

export interface TelemetryStore {
	recordToolInvocation(metric: ToolInvocationMetric): Promise<void>;
	recordRunTelemetry(record: RunTelemetryRecord): Promise<void>;
	/** Optional: record idempotent run-level outcome attribution for an active/loaded skill. */
	recordSkillRunOutcome?(outcome: SkillRunOutcomeRecord): Promise<void>;
	listToolInvocations(tenantId: string, limit?: number): Promise<ToolInvocationMetric[]>;
	getRecentToolSequences(tenantId: string, userId?: string, limit?: number): Promise<string[][]>;
	getSkillMetrics(tenantId: string, kind?: "tool" | "skill"): Promise<SkillHealthMetric[]>;
	listDisabledSkills(tenantId: string): Promise<string[]>;
	setSkillDisabled(
		tenantId: string,
		skillName: string,
		disabled: boolean,
		reason?: string,
		nowMs?: number,
	): Promise<void>;
}

/**
 * Transport- and SDK-agnostic fast-model JSON completion interface used by
 * MemoryConsolidator so `src/memory/` has zero dependency on Pi AI.
 */
export interface FastModelClient {
	completeJson<T = unknown>(
		systemPrompt: string,
		userPrompt: string,
		options?: { readonly signal?: AbortSignal },
	): Promise<{ readonly rawText: string; readonly parsed: T | null }>;
}

/** Search mode for indexed file/code content retrieval. */
export type FileSearchMode = "lexical" | "semantic" | "hybrid";

/**
 * Runtime-bound scope for file search. Always derived from `ConversationMetaDoc` / `TenantContext`,
 * never from LLM tool arguments.
 */
export interface FileSearchScope {
	readonly tenantId: string;
	readonly userId: string;
	readonly workspaceId?: string;
}

export interface FileSymbolInfo {
	readonly name: string;
	readonly kind?: string;
	readonly line?: number;
}

export interface FileMatchHit {
	readonly path: string;
	readonly title?: string;
	readonly language?: string;
	readonly format?: string;
	readonly dataset?: string;
	readonly score: number;
	/** 1-based line number of the best matching passage or symbol definition when available. */
	readonly line?: number;
	/** Compact matched passage or excerpt (never an unbounded whole file). */
	readonly snippet?: string;
	readonly symbols?: readonly FileSymbolInfo[];
	readonly symbolCount?: number;
	/** Additional paths carrying byte-identical content when deduplicated by the engine (e.g. XERJ `ax_paths`). */
	readonly duplicatePaths?: readonly string[];
}

export interface FileSearchResult {
	readonly hits: readonly FileMatchHit[];
	readonly total: number;
	readonly tookMs?: number;
	readonly engine: string;
	readonly mode: FileSearchMode;
	/** Non-fatal engine notices (e.g. staleness hints, semantic->lexical fallback, or backup engine note). */
	readonly notes?: readonly string[];
}

export interface FileFindOptions {
	/** Filename, path fragment, wildcard pattern (e.g. `*budget*`), or keywords. */
	readonly query?: string;
	/** File extension without leading dot (e.g. `"ts"`, `"md"`, `"rs"`). */
	readonly extension?: string;
	/** Source language filter (e.g. `"typescript"`, `"rust"`, `"python"`). */
	readonly language?: string;
	/** Relative directory prefix within the indexed workspace (e.g. `"src/memory/"`). */
	readonly pathPrefix?: string;
	readonly limit?: number;
	readonly signal?: AbortSignal;
}

export interface FileContentSearchOptions {
	readonly query: string;
	readonly mode?: FileSearchMode;
	readonly pathPrefix?: string;
	readonly extension?: string;
	readonly language?: string;
	readonly limit?: number;
	/** Max characters kept per hit snippet (default 420). */
	readonly maxSnippetChars?: number;
	readonly signal?: AbortSignal;
}

export interface FileSymbolDefOptions {
	readonly symbol: string;
	readonly kind?: string;
	readonly language?: string;
	readonly pathPrefix?: string;
	readonly limit?: number;
	readonly signal?: AbortSignal;
}

export interface FileIndexDatasetSummary {
	readonly index: string;
	readonly dataset?: string;
	readonly docCount?: number;
	readonly languages?: readonly string[];
	readonly samplePaths?: readonly string[];
}

export interface FileIndexMapResult {
	readonly engine: string;
	readonly indexScope: string;
	readonly datasets: readonly FileIndexDatasetSummary[];
	readonly totalDocs?: number;
	readonly notes?: readonly string[];
}

export interface FileSearchHealth {
	readonly ok: boolean;
	readonly engine: string;
	readonly version?: string;
	readonly latencyMs?: number;
	readonly error?: string;
}

/**
 * Optional, injected indexed file & code search service (e.g. `XerjFileSearchService` or
 * `LocalWorkspaceFileSearchService`). Keeps search engine internals outside the core harness.
 */
export interface FileSearchService {
	readonly engine: string;
	findFiles(scope: FileSearchScope, options: FileFindOptions): Promise<FileSearchResult>;
	searchContent(scope: FileSearchScope, options: FileContentSearchOptions): Promise<FileSearchResult>;
	findSymbolDefinitions(scope: FileSearchScope, options: FileSymbolDefOptions): Promise<FileSearchResult>;
	getIndexMap?(
		scope: FileSearchScope,
		options?: { readonly limit?: number; readonly signal?: AbortSignal },
	): Promise<FileIndexMapResult>;
	healthCheck?(signal?: AbortSignal): Promise<FileSearchHealth>;
}

export interface AppCapabilities {
	readonly memory: MemoryService;
	readonly artifacts: ArtifactStore;
	readonly telemetry: TelemetryStore;
	readonly fastModel?: FastModelClient;
	readonly fileSearch?: FileSearchService;
	readonly skillsDir: string;
	readonly maxToolOutputBytes: number;
	readonly staleSkillDays: number;
}
