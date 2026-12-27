import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { loadConfig, parseModelSpec, type AppConfig } from "./config.js";
import type {
	AppCapabilities,
	ArtifactMetadata,
	ArtifactReadResult,
	ArtifactStore,
	EmbeddingProvider,
	FastModelClient,
	FileContentSearchOptions,
	FileFindOptions,
	FileIndexDatasetSummary,
	FileIndexMapResult,
	FileMatchHit,
	FileSearchHealth,
	FileSearchMode,
	FileSearchResult,
	FileSearchScope,
	FileSearchService,
	FileSymbolDefOptions,
	FileSymbolInfo,
	Reranker,
	FrictionSignal,
	FrictionSignalKind,
	LongTermMemory,
	MemoryKind,
	MemoryMutationOp,
	MemorySearchResult,
	MemoryService,
	MemoryStatus,
	MidTermEpisode,
	PendingEpisodeScope,
	RunTelemetryRecord,
	SkillHealthMetric,
	SkillRunOutcomeRecord,
	TelemetryStore,
	ToolInvocationMetric,
	ToolTraceItem,
} from "./contracts/app-capabilities.js";
import type {
	AgentProfileSummary,
	ConversationInfo,
	ConversationMode,
	CreateConversationInput,
	HarnessEvent,
	HarnessPort,
	LiveStatusView,
	ModelSpec,
	PendingApproval,
	SettledSubmission,
	SideQuestionAnswer,
	SignalDeliveryInput,
	SignalDeliveryResult,
	SpeculateConversationOptions,
	SpeculateConversationResult,
	SpeculativeBranchOutcome,
	SpeculativeCandidate,
	SubmissionHandle,
	SubmitMessageInput,
	TaskSettlementView,
	ThinkingLevelSetting,
	ToolPackSummary,
	ToolSlotView,
	TranscriptEntryView,
	UsageBucketView,
	UsageSummaryView,
} from "./contracts/harness-port.js";
import { ADMIN_PERMISSIONS, DEFAULT_PERMISSIONS, hasPermission, validateTenantContext, type TenantContext } from "./contracts/tenant-context.js";
import { ReplayEvalRunner, type EvalSuiteResult } from "./evals/replay-runner.js";
import {
	aggregateParetoMetrics,
	comparePareto,
	type EvalCase,
	type EvalCaseResult,
	type EvalSeedTurn,
	type EvalSplit,
	type ParetoComparison,
	type ParetoMetrics,
} from "./evals/types.js";
import { computeRunOutcomeRating, createCaptureTelemetryExtension } from "./extensions/capture-telemetry.ext.js";
import {
	buildEvalCaseFromTranscript,
	checkAgainstBaseline,
	EvalSetError,
	loadEvalSet,
	parseEvalCases,
	readBaseline,
	redactForEval,
	writeBaseline,
	type EvalBaseline,
	type RegressionReport,
} from "./evals/eval-set.js";
import {
	deleteStagedEval,
	FrictionEvalHarvester,
	getStagedEval,
	listStagedEvals,
	normalizePromptHash,
	promoteStagedEval,
	STAGED_EVALS_DIRNAME,
	type FrictionEvalHarvesterOptions,
	type HarvestReport,
	type StagedEvalMetadata,
	type StagedEvalRecord,
} from "./evals/harvester.js";
import {
	ADDENDUM_LIMITS,
	composePrompt,
	evaluateGate,
	IMPROVEMENT_TARGETS,
	lintAddendum,
	type CandidateDraft,
	type CandidateScope,
	type GateOptions,
	type GateVerdict,
	type ImprovementTarget,
	type LintAddendumOptions,
} from "./learning/self-improve/candidate.js";
import {
	buildTrajectoryContrasts,
	candidateDestinationKey,
	ContrastiveComposer,
	deterministicDeduplicatedMerge,
	type ComposedCandidate,
	type SurvivingCandidate,
	type TrajectoryContrast,
} from "./learning/self-improve/composer.js";
import {
	ImprovementError,
	ImprovementStore,
	type CanaryMonitorState,
	type ImprovementRecord,
	type ImprovementStatus,
} from "./learning/self-improve/improvement-store.js";
import { LessonLedger, type ImprovementLesson, type RecordLessonInput } from "./learning/self-improve/lesson-ledger.js";
import { FastModelProposer, StaticProposer } from "./learning/self-improve/llm-proposer.js";
import { ImprovementService, type RunImprovementOptions } from "./learning/self-improve/service.js";
import {
	mergeSampleResults,
	SelfImprover,
	type CandidateProposer,
	type ImprovementRunMode,
	type ImprovementRunReport,
	type ProbeSurfaceOverride,
} from "./learning/self-improve/self-improver.js";
import { composeVerifierPrompt, createVerifierExtension } from "./extensions/verifier.ext.js";
import { createLogger, serializeError } from "./logger.js";
import { RetentionService, type RetentionServiceOptions } from "./runtime/retention.js";
import { createContextPrunerExtension, pruneMessagesForContext, type PruneContextResult } from "./extensions/context-pruner.ext.js";
import {
	createMcpAdapterExtension,
	createToolSearchExtension,
	syncMcpServerToolsToRegistry,
} from "./extensions/mcp-adapter.ext.js";
import { JsonlTraceExporter } from "./runtime/trace-export.js";
import { createHeliosCodemode, type CodemodeHandle } from "./extensions/codemode.ext.js";
import { createCorePromptExtension, DEFAULT_STATIC_SYSTEM_PROMPT } from "./extensions/core-prompt.ext.js";
import {
	createGuardShapingExtension,
	DEFAULT_READ_ONLY_TOOLS,
	DEFAULT_TOOL_PERMISSIONS,
	ToolGateApprovalSignal,
} from "./extensions/guard-shaping.ext.js";
import {
	formatMcpToolName,
	HttpMcpTransport,
	McpRegistry,
	parseMcpServersEnv,
	StdioMcpTransport,
	validateMcpServerUrl,
	type McpContentItem,
	type McpJsonRpcRequest,
	type McpJsonRpcResponse,
	type McpServerConfig,
	type McpServerSummary,
	type McpToolAnnotations,
	type McpToolCallResult,
	type McpToolDescriptor,
	type McpTransport,
	type StdioMcpTransportOptions,
} from "./mcp/mcp-client.js";
import {
	buildPermissionPolicyFromEnv,
	DEFAULT_TOOL_GATE_APPROVAL_TIMEOUT_MS,
	evaluatePermissionPolicy,
	matchesToolPattern,
	PermissionAuditStore,
	type PermissionAuditEntry,
	type PermissionDecision,
	type PermissionPolicyConfig,
	type PermissionRule,
	type PermissionTier,
} from "./security/permission-policy.js";
import {
	DEFAULT_SECRET_PATTERNS,
	redactSecrets,
	type SecretPattern,
	type SecretRedactionOptions,
	type SecretRedactionResult,
} from "./security/secret-redactor.js";
import {
	canonicalJson,
	hashToolArgs,
	ToolIdempotencyLedger,
	type ToolIdempotencyClaimResult,
	type ToolIdempotencyKey,
	type ToolIdempotencyLedgerOptions,
	type ToolIdempotencyRecord,
	type ToolIdempotencyStatus,
} from "./security/tool-idempotency.js";
import {
	buildFrozenCoreMemoryPatch,
	buildFrozenSkillsIndexPatch,
	refreshFrozenCoreMemory,
	refreshFrozenSkillsIndex,
	type FrozenCoreMemoryPatch,
	type FrozenSkillsIndexPatch,
} from "./harness/app-documents.js";
import {
	createSubagentToolPack,
	narrowSubagentPermissions,
	type SubagentProfile,
	type SubagentToolPackOptions,
} from "./tools/subagent.tools.js";
import {
	createBudgetExtension,
	createDefaultMaxTurnsInitializer,
	type BudgetDiagnostic,
} from "./extensions/budget.ext.js";
import {
	BudgetGate,
	BudgetStore,
	budgetLimitsFromConfig,
	createBudgetGatedModels,
	createFastModelBudget,
	type BudgetLimits,
	type UsageRecord,
} from "./runtime/budget.js";
import { buildHarnessSettings, type ProviderCircuitBreakers } from "./runtime/resilience.js";
import {
	createSkillsLoaderExtension,
	formatFrozenSkillsIndex,
	loadSkillCatalog,
	readSkillBody,
	type SkillFrontmatter,
} from "./extensions/skills-loader.ext.js";
import { createSleepCycleExtension, type SleepCycleRetryOptions } from "./extensions/sleep-cycle.ext.js";
import {
	AgentProfileRegistry,
	createDefaultAgentProfileRegistry,
	DEFAULT_AGENT_PROFILES,
	resolveProfileMemoryUserId,
	type AgentProfileConfig,
	type DefaultAgentProfileRegistryOptions,
} from "./harness/agent-profiles.js";
import { ConversationService } from "./harness/conversation-svc.js";
import { HarnessRegistryManager, type ToolPackDefinition } from "./harness/registry.js";
import {
	SqlitePersonalStore,
	type DailyBriefing,
	type PersonalNote,
	type PersonalReminder,
	type PersonalReminderStatus,
	type PersonalTask,
	type PersonalTaskPriority,
	type PersonalTaskStatus,
} from "./personal/personal-store.js";
import { SimLog, type SimLogEntry, type SimLogEntryInput, type SimLogOutcome, type SimLogSummary } from "./learning/sim-log.js";
import { SkillDojo, type SkillDojoEvaluation, type SkillDojoOptions } from "./learning/skill-dojo.js";
import { SkillForge, type MinedWorkflow, type SkillForgeOptions } from "./learning/skill-forge.js";
import {
	DEFAULT_CONSOLIDATION_GATES,
	MemoryConsolidator,
	type ConsolidationGateConfig,
	type ConsolidationPlan,
	type ConsolidationReport,
	type ProposedConsolidationOp,
	type RejectedProposal,
} from "./memory/consolidator.js";
import { AppDatabase, type AppDatabaseOptions } from "./memory/db.js";
import { detectFrictionSignals, type FrictionAnalysisInput, type FrictionAnalysisResult } from "./memory/friction-signals.js";
import { SqliteArtifactStore, SqliteMemoryService, SqliteTelemetryStore } from "./memory/sqlite-memory.js";
export type { EmbeddingProvider, Reranker } from "./contracts/app-capabilities.js";
export {
	customProviderModelSpec,
	validateCustomProvider,
	type CustomProviderConfig,
} from "./runtime/custom-provider.js";
export type { ToolPackDefinition } from "./harness/registry.js";
export { createTenantScopedTool, defineToolPack } from "./tools/tool-pack.js";
export {
	HttpEmbeddingProvider,
	HttpReranker,
	RouterEmbeddingProvider,
	type HttpEmbeddingProviderOptions,
	type HttpRerankerOptions,
} from "./embeddings/provider.js";
export { HttpRerankBackend, OnnxRerankBackend, RerankService, runRerankSelfTest, type RerankSelfTestResult } from "./embeddings/rerank.js";
export { EmbeddingRouter, type EmbeddingRouterOptions } from "./embeddings/router.js";
export { createEmbedHttpServer, type EmbedHttpServerOptions } from "./embeddings/server.js";
export { loadEmbedServerConfig, type EmbedServerConfig } from "./embeddings/config.js";
export { buildEmbeddingService, type BuiltEmbeddingService } from "./embeddings/factory.js";
export { runEmbeddingSelfTest, type SelfTestResult } from "./embeddings/self-test.js";
export { EmbeddingError, type EmbeddingBackend, type EmbeddingInputType, type SimilarityCalibration } from "./embeddings/types.js";
export {
	DEFAULT_SEVERITY_WEIGHTS,
	type FrictionOptions,
	type SeverityWeights,
} from "./memory/friction-signals.js";
export {
	DEFAULT_RANKING_WEIGHTS,
	calibrateCosine,
	calibrateLexicalScore,
	fuseRetrievalSignals,
	l2Normalize,
	type MultiLaneSignals,
	type RankingOptions,
	type RankingWeights,
} from "./memory/retrieval.js";
export {
	buildBipartiteGraph,
	canonicalizeEntityName,
	extractEntities,
	extractQueryEntities,
	extractRelations,
	runEntityPpr,
	type BipartiteMemoryGraph,
	type EntityGraphEdge,
	type ExtractedEntity,
	type ExtractedEntityType,
	type ExtractedRelation,
	type PprResult,
} from "./memory/graph.js";
export {
	buildRelativeTemporalHints,
	detectHistoricalIntent,
	extractTemporalAnchors,
	scoreTemporalAlignment,
	type HistoricalIntent,
	type TemporalAnchor,
	type TemporalPrecision,
} from "./memory/temporal.js";
export {
	MEMORY_LIMITS,
	renderUntrustedMemoryBlock,
	sanitizeMemoryKey,
	sanitizeMemoryText,
	type SanitizeResult,
} from "./memory/sanitize.js";
import { HostRuntime, SingleWriterLockError } from "./runtime/host-runtime.js";
import {
	createFastModelClient,
	createModelCatalog,
	type FastModelClientOptions,
	type RecordedModelRequest,
	type ScriptedTurnOutput,
	type TestModelController,
	type TestModelHandler,
} from "./runtime/model-catalog.js";
import {
	ManualWakeScheduler,
	NodeWakeScheduler,
	type WakeScheduler,
	type WakeState,
} from "./runtime/wake-scheduler.js";
import {
	SleepCycleScheduler,
	type SleepCycleSchedulerOptions,
	type SleepSchedulerTimer,
	type SleepTickReport,
} from "./runtime/sleep-scheduler.js";
import {
	ImprovementScheduler,
	type CanaryRollbackAlert,
	type ImprovementAutoPromoteMode,
	type ImprovementSchedulerOptions,
	type ImprovementSchedulerStatus,
	type ImprovementTickReport,
} from "./runtime/improvement-scheduler.js";
import {
	gateProposedSkillWithEval,
	listProposedSkills,
	loadSkillFrontmatter,
	parseSkillFrontmatter,
	promoteProposedSkill,
	PROPOSED_SKILLS_DIRNAME,
	proposeSkillDrafts,
	rejectProposedSkill,
	sanitizeSkillName,
	sweepEvalStagedSkills,
	type SkillEvalGateResult,
	type SkillFrontmatterParse,
} from "./learning/skill-promotion.js";
import { createArtifactToolPack } from "./tools/artifact.tools.js";
import {
	createDokployToolPack,
	DOKPLOY_READ_ONLY_TOOLS,
	DOKPLOY_TOOL_PERMISSIONS,
	type DokployToolPackOptions,
} from "./tools/dokploy.tools.js";
import {
	ApprovalDecisionSignal,
	createExampleDomainToolPack,
	InMemoryDomainStore,
	type DomainRecord,
	type DomainStore,
	type InMemoryDomainStoreHooks,
} from "./tools/example-domain.tools.js";
import {
	createGitHubToolPack,
	GITHUB_READ_ONLY_TOOLS,
	GITHUB_TOOL_PERMISSIONS,
	type GitHubToolPackOptions,
} from "./tools/github.tools.js";
import {
	createPersonalToolPack,
	PERSONAL_READ_ONLY_TOOLS,
	PERSONAL_TOOL_PERMISSIONS,
} from "./tools/personal.tools.js";
import { createPlanToolPack, PLAN_LIMITS, renderPlan, unfinishedSteps } from "./tools/plan.tools.js";
import { createMemoryToolPack } from "./tools/memory.tools.js";
import {
	createVpsSshToolPack,
	validateSafeExecCommand,
	VPS_READ_ONLY_TOOLS,
	VPS_TOOL_PERMISSIONS,
	type CommandSafetyResult,
	type SshExecOptions,
	type SshExecResult,
	type SshExecutor,
	type VpsSshToolPackOptions,
} from "./tools/vps-ssh.tools.js";
import {
	createFileSearchToolPack,
	formatFileFindOutput,
	formatFileIndexMapOutput,
	formatFileSearchOutput,
	formatFileSymbolDefOutput,
	type FileSearchToolPackOptions,
} from "./tools/file-search.tools.js";
import {
	formatXerjScopePrefix,
	MAX_NODE_TIMER_MS,
	normalizePathPrefix,
	sanitizeXerjIndexSlug,
	validateXerjBaseUrl,
	XerjFileSearchService,
	XerjRequestError,
	type XerjFileSearchOptions,
	type XerjScopeMode,
} from "./search/xerj-client.js";
import {
	LocalWorkspaceFileSearchService,
	matchGlob,
	type LocalWorkspaceFileSearchOptions,
} from "./search/local-workspace.js";
import {
	FallbackFileSearchService,
	type FallbackFileSearchOptions,
} from "./search/resilient-search.js";
import { createHttpServer, type WebhookIngressOptions } from "./transport/http-server.js";
import { registerCustomProvider, type CustomProviderConfig } from "./runtime/custom-provider.js";

export interface BootstrapHarnessOptions {
	/**
	 * Tool packs defined by the embedding application (for example tools the host executes itself). They are
	 * registered after the built-in packs, enabled by default, and subject to the same guards, redaction and
	 * output shaping as every built-in tool. A pack whose name equals a built-in pack replaces it.
	 */
	readonly extraToolPacks?: readonly ToolPackDefinition[];
	/**
	 * One model served by an endpoint the host already chose and authenticated. Registered alongside the
	 * built-in providers; point `config.mainModel` / `config.fastModel` at `customProviderModelSpec(...)` to use it.
	 */
	readonly customProvider?: CustomProviderConfig;
	/** Reserved for an isolated, single-conversation chat sidecar. */
	readonly embeddedChat?: { readonly history: readonly { readonly user: string; readonly assistant: string }[] };
	/**
	 * When true (local single-user desktop sidecar only), return secret-redacted failure details instead of
	 * collapsing them via `clientSafeDetail`. Always false for network/HTTP servers.
	 */
	readonly exposeFailureDetail?: boolean;
	/** Whether this runtime can own detached subagents. Defaults to true for standalone runtimes. */
	readonly allowBackgroundSubagents?: boolean;
	/**
	 * Gated self-improvement loop. `false` disables it (used by the isolated probe harnesses it spawns itself).
	 * `proposer` overrides the default fast-model proposer; `gate` tunes the acceptance gate.
	 */
	readonly improvements?:
		| false
		| {
				readonly proposer?: CandidateProposer;
				readonly composer?: ContrastiveComposer;
				readonly gate?: GateOptions;
				readonly maxCandidates?: number;
				readonly samples?: number;
		  };
	/** Autonomous periodic self-improvement scheduler overrides. `false` disables it. */
	readonly improvementScheduler?:
		| false
		| Partial<Omit<ImprovementSchedulerOptions, "appDb" | "improvements" | "evalsDir">>;
	/** Optional surface overrides used internally by isolated self-improvement probe harnesses. */
	readonly probeSurfaceOverrides?: {
		readonly toolGuidance?: ReadonlyMap<string, string>;
		readonly verifierRubrics?: readonly string[];
		/** Skill-draft probe: stage this draft in an isolated temp skills dir for the probe harness. */
		readonly skillDraft?: { readonly skillName: string; readonly addendum: string };
	};
	/**
	 * Shared spend ledger override (defaults to `new BudgetStore(appDb.db)`). Self-improvement
	 * probe harnesses receive the PARENT store here so probe main-model spend lands in the
	 * parent ledger the improvement scheduler's daily cap reads.
	 */
	readonly budgetStore?: BudgetStore;
	/**
	 * Default behaviour of the offline TestModel when no scripted turn is queued. Lets deterministic tests make the
	 * "model" react to its system prompt (also inherited by self-improvement probe harnesses).
	 */
	readonly mockMainHandler?: TestModelHandler;
	/** Telemetry adapter for Pi Durable spans (e.g. OpenTelemetry). Overrides the `TRACE_EXPORT_PATH` JSONL exporter. */
	readonly telemetry?: import("@earendil-works/pi-telemetry").TelemetryContext;
	/** Apply operator-approved prompt addenda from `config.improvementsDir` on startup (default true). */
	readonly applyActiveImprovements?: boolean;
	readonly config?: Partial<AppConfig>;
	readonly capabilities?: Partial<AppCapabilities>;
	/**
	 * Optional embeddings for hybrid memory retrieval (lexical FTS re-ranked with cosine similarity).
	 * Ignored when `capabilities.memory` is supplied (configure that service directly).
	 */
	readonly embeddingProvider?: EmbeddingProvider;
	/** Optional cross-encoder reranker for memory search (positive evidence on the top fused candidates). */
	readonly reranker?: Reranker;
	/** Optional indexed file/code search engine (e.g. `XerjFileSearchService` or `LocalWorkspaceFileSearchService`). */
	readonly fileSearch?: FileSearchService;
	readonly domainStore?: DomainStore;
	readonly wakeScheduler?: WakeScheduler;
	readonly now?: () => number;
	readonly staticSystemPrompt?: string;
	readonly toolPermissions?: Readonly<Record<string, string>>;
	readonly consolidationGates?: Partial<ConsolidationGateConfig>;
	readonly autoResume?: boolean;
	readonly registerRealProviders?: boolean;
	/** Budget enforcement extras; the limits themselves come from `config` (MAX_CONVERSATION_TOKENS etc.). */
	readonly budget?: {
		/** Dollar cost of one usage record; default is Pi AI's catalog-derived `usage.cost.total`. */
		readonly estimateCostUsd?: (usage: UsageRecord) => number;
		/** Called whenever a generation is blocked by a budget; default writes a JSON warning line to stderr. */
		readonly onDiagnostic?: (diagnostic: BudgetDiagnostic) => void;
	};
	/** Fast-model resilience overrides (injectable sleep/clock/random for tests, event sink). */
	readonly fastModelResilience?: Pick<FastModelClientOptions, "deps" | "onEvent" | "breaker">;
	/** Retry/backoff for the sleep-cycle fast-model consolidate phase (defaults: 3 attempts, 250ms base). */
	readonly consolidationRetry?: SleepCycleRetryOptions;
	/**
	 * Periodic sleep-cycle scheduler overrides. `false` disables it. Defaults come from
	 * `config.sleepCycleIntervalMs` / `config.sleepCycleSchedulerEnabled`.
	 */
	readonly sleepCycleScheduler?:
		| false
		| Partial<Omit<SleepCycleSchedulerOptions, "harness" | "memory" | "appDb">>;
	/** Data-retention sweeper overrides. `false` disables it. Defaults come from the `RETENTION_*` config. */
	readonly retention?: false | Partial<Omit<RetentionServiceOptions, "appDb">>;
	/** Three-tier tool permission policy (`allow` | `ask` | `deny`) merged ahead of env config. */
	readonly permissionPolicy?: PermissionPolicyConfig;
	/** Security extras: additional secret redaction patterns and extra read-only tools permitted in Plan Mode. */
	readonly security?: {
		readonly extraRedactionPatterns?: readonly SecretPattern[];
		readonly readOnlyTools?: readonly string[];
		readonly taskScopedIdempotencyTools?: readonly string[];
	};
	/** External MCP servers (lazy discovery + deferred tool registration) merged with `MCP_SERVERS`. */
	readonly mcpServers?: readonly McpServerConfig[];
	/** Optional custom advisor model client for `advisor_consult` (defaults to `capabilities.fastModel`). */
	readonly advisorClient?: FastModelClient;
	/** Optional pre-built agent/subagent profile registry (defaults to built-in personal, researcher, reviewer, worker, devops-triage, devops-ops). */
	readonly profileRegistry?: AgentProfileRegistry;
	/** Additional or replacement agent/subagent profiles merged into the default registry. */
	readonly extraProfiles?: readonly AgentProfileConfig[];
	/** Per-profile overrides (e.g. custom model, timeoutMs, allowedToolPacks) merged into built-in profiles. */
	readonly profileOverrides?: Readonly<Record<string, Partial<Omit<AgentProfileConfig, "name">>>>;
	/** Optional custom SQLite personal assistant store (defaults to `new SqlitePersonalStore(appDb.db)`). */
	readonly personalStore?: SqlitePersonalStore;
	/** Optional native VPS SSH ToolPack configuration (overrides `VPS_SSH_*` env vars). */
	readonly vpsSsh?: VpsSshToolPackOptions;
	/** Optional native GitHub ToolPack configuration (overrides `GITHUB_*` env vars). */
	readonly github?: GitHubToolPackOptions;
	/** Optional native Dokploy ToolPack configuration (overrides `DOKPLOY_*` env vars). */
	readonly dokploy?: DokployToolPackOptions;
}

export interface BootstrappedHarness {
	readonly config: AppConfig;
	readonly harness: HarnessPort;
	readonly capabilities: AppCapabilities;
	readonly testModel: TestModelController;
	readonly domainStore: DomainStore;
	/** SQLite-backed personal assistant store (tasks, notes, reminders). */
	readonly personalStore: SqlitePersonalStore;
	/** Registered agent/subagent profiles (personal, researcher, reviewer, worker, devops-triage, devops-ops, ...). */
	readonly profileRegistry: AgentProfileRegistry;
	readonly appDb: AppDatabase;
	readonly simLog: SimLog;
	readonly skillForge: SkillForge;
	readonly skillDojo: SkillDojo;
	readonly wakeScheduler: WakeScheduler;
	/** Per-tenant daily spend ledger and budget-block event log (tables created lazily in the app DB). */
	readonly budgetStore: BudgetStore;
	/** Effective budget limits (0 = unlimited). */
	readonly budgetLimits: BudgetLimits;
	/** Fast-model per-provider circuit breakers (`.snapshot()` for health reporting). */
	readonly circuitBreakers: ProviderCircuitBreakers;
	/** Periodic sleep-cycle scheduler (inactive when disabled via config or `sleepCycleScheduler: false`). */
	readonly sleepCycleScheduler: SleepCycleScheduler;
	/** Retention sweeper for append-only operational tables (undefined when disabled). */
	readonly retention?: RetentionService;
	/** Codemode sandbox handle; undefined when `CODEMODE_ENABLED=false`. */
	readonly codemode?: CodemodeHandle;
	/** Gated self-improvement service (propose/probe/contrastive-compose, approval & canary rollback). Undefined for isolated probe harnesses. */
	readonly improvements?: ImprovementService;
	/** Persistent Harnessing-level LessonLedger. */
	readonly lessonLedger: LessonLedger;
	/** Automated Friction-to-Eval harvester. */
	readonly evalHarvester: FrictionEvalHarvester;
	/** Autonomous improvement scheduler (undefined when `improvements: false`). */
	readonly improvementScheduler?: ImprovementScheduler;
	/** JSONL span exporter when `TRACE_EXPORT_PATH` is set. */
	readonly traceExporter?: JsonlTraceExporter;
	/** SQLite-backed permission audit log & pending tool-gate approvals store. */
	readonly permissionAuditStore: PermissionAuditStore;
	/** Generic SQLite tool-execution idempotency ledger for unsafe mutating tools. */
	readonly toolIdempotencyLedger: ToolIdempotencyLedger;
	/** Lazy MCP server registry (servers configured via `MCP_SERVERS` or `options.mcpServers`). */
	readonly mcpRegistry: McpRegistry;
	close(): Promise<void>;
}

/** Renders a skill-draft probe addendum as a staged SKILL.md (evaluating + eval-staged marker, single status). */
function renderProbeSkillDraft(addendum: string, skillName: string): string {
	const normalized = addendum.replace(/\r\n/g, "\n");
	const match = normalized.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
	if (!match) {
		return [
			"---",
			`name: ${skillName}`,
			"description: Probed skill draft.",
			"status: evaluating",
			"eval-staged: true",
			"---",
			"",
			normalized,
		].join("\n");
	}
	const frontmatter = (match[1] ?? "")
		.split("\n")
		.filter((line) => !/^\s*(status|eval-staged)\s*:/.test(line.trim()))
		.map((line) => (/^name\s*:/.test(line.trim()) ? `name: ${skillName}` : line))
		.join("\n");
	return ["---", "status: evaluating", "eval-staged: true", frontmatter, "---", match[2] ?? ""].join("\n");
}

/** Removes a probe temp skills dir, unlinking symlinked catalog entries first so targets are never traversed. */
function removeProbeSkillsDir(dir: string): void {
	try {
		for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
			const entryPath = path.join(dir, entry.name);
			try {
				if (fs.lstatSync(entryPath).isSymbolicLink()) {
					try {
						fs.unlinkSync(entryPath);
					} catch {
						fs.rmdirSync(entryPath);
					}
				}
			} catch {
				// already gone
			}
		}
	} catch {
		// temp dir already gone
	}
	fs.rmSync(dir, { recursive: true, force: true });
}

/**
 * Composes and opens the complete durable agent runtime behind the Pi-free
 * `HarnessPort` facade. Safe for both standalone HTTP execution and direct
 * TypeScript embedding inside a larger LLM application.
 */
export async function bootstrapHarness(options: BootstrapHarnessOptions = {}): Promise<BootstrappedHarness> {
	const baseConfig = loadConfig();
	const config: AppConfig = {
		...baseConfig,
		...options.config,
	};

	const now = options.now ?? (() => Date.now());
	const appDb = AppDatabase.open({ dbPath: config.appDbPath });

	// Spend ledger shared by the main-conversation budget extension and the background fast-model budget.
	const budgetLimits = budgetLimitsFromConfig(config);
	const budgetStore = options.budgetStore ?? new BudgetStore(appDb.db, { now });
	// Recorder is also created when only the improvement daily cap is set: createFastModelBudget
	// with 0 fast-model limits never blocks (its guard checks limits > 0) but its onUsage still
	// records spend into the shared ledger the improvement scheduler cap reads.
	const fastModelBudget =
		config.maxFastModelDailyTokens > 0 || config.maxFastModelDailyCostUsd > 0 || config.improvementDailyMaxCostUsd > 0
			? createFastModelBudget({
					store: budgetStore,
					maxDailyTokens: config.maxFastModelDailyTokens,
					maxDailyCostUsd: config.maxFastModelDailyCostUsd,
					now,
					estimateCostUsd: options.budget?.estimateCostUsd,
				})
			: undefined;

	const catalog = createModelCatalog({
		mainModel: config.mainModel,
		fastModel: config.fastModel,
		useMockModels: config.useMockModels,
		registerRealProviders: options.registerRealProviders,
		fastModelResilience: {
			fallbacks: config.fastModelFallbacks,
			timeoutMs: config.fastModelTimeoutMs,
			maxRetries: config.fastModelMaxRetries,
			...(fastModelBudget ? { guard: fastModelBudget.guard, onUsage: fastModelBudget.onUsage } : {}),
			...options.fastModelResilience,
			breaker: {
				failureThreshold: config.circuitBreakerFailureThreshold,
				cooldownMs: config.circuitBreakerCooldownMs,
				...options.fastModelResilience?.breaker,
			},
		},
	});

	if (options.mockMainHandler) catalog.testModel.setDefaultMainHandler(options.mockMainHandler);
	if (options.customProvider) {
		try {
			registerCustomProvider(catalog.models, options.customProvider, options.embeddedChat?.history);
		} catch (error) {
			appDb.close();
			throw error;
		}
	}

	const memory =
		options.capabilities?.memory ??
		new SqliteMemoryService(appDb, {
			now,
			...(options.embeddingProvider ? { embeddingProvider: options.embeddingProvider } : {}),
			...(options.reranker ? { reranker: options.reranker, rerankCandidates: config.rerankCandidates } : {}),
		});
	const artifacts =
		options.capabilities?.artifacts ??
		new SqliteArtifactStore(appDb, {
			artifactsDir: config.appDbPath === ":memory:" ? undefined : config.artifactsDir,
			now,
		});
	const telemetry = options.capabilities?.telemetry ?? new SqliteTelemetryStore(appDb, { now });
	const fileSearch = options.capabilities?.fileSearch ?? options.fileSearch;

	const capabilities: AppCapabilities = {
		memory,
		artifacts,
		telemetry,
		fastModel: options.capabilities?.fastModel ?? catalog.fastModelClient,
		...(fileSearch ? { fileSearch } : {}),
		skillsDir: options.capabilities?.skillsDir ?? config.skillsDir,
		maxToolOutputBytes: options.capabilities?.maxToolOutputBytes ?? config.maxToolOutputBytes,
		staleSkillDays: options.capabilities?.staleSkillDays ?? config.staleSkillDays,
	};

	// Quarantine any eval-gate staging copy left by a crashed gate run before the catalog is
	// read for frozen indexes, so an unapproved draft can never go live via a stale stage.
	// Skill-draft probes stage their draft in an isolated temp catalog marked evaluating/
	// eval-staged; sweeping that temp dir at probe bootstrap would delete the draft being
	// probed, so the sweep is skipped only for those internal probe bootstraps.
	if (!options.probeSurfaceOverrides?.skillDraft) {
		sweepEvalStagedSkills(capabilities.skillsDir);
	}

	const simLog = new SimLog(appDb, { now });
	const lessonLedger = new LessonLedger(appDb, { now });
	const skillForge = new SkillForge();
	const skillDojo = new SkillDojo(capabilities.telemetry, { staleSkillDays: capabilities.staleSkillDays, simLog });
	const permissionAuditStore = new PermissionAuditStore(appDb.db, { now });
	const toolIdempotencyLedger = new ToolIdempotencyLedger(appDb.db, { now });
	const personalStore = options.personalStore ?? new SqlitePersonalStore(appDb.db, { now });
	const mcpRegistry = new McpRegistry({
		now,
		servers: [...config.mcpServers, ...(options.mcpServers ?? [])],
	});

	const devopsModelOverride =
		config.devopsModel && !config.useMockModels ? { model: config.devopsModel } : undefined;
	const profileRegistry =
		options.profileRegistry ??
		createDefaultAgentProfileRegistry({
			extraProfiles: options.extraProfiles,
			overrides: {
				...(devopsModelOverride
					? {
							"devops-triage": { ...devopsModelOverride, ...options.profileOverrides?.["devops-triage"] },
							"devops-ops": { ...devopsModelOverride, ...options.profileOverrides?.["devops-ops"] },
						}
					: {}),
				...options.profileOverrides,
			},
		});

	const envPolicy = buildPermissionPolicyFromEnv({
		approvalRequiredTools: config.toolApprovalRequired,
		deniedTools: config.toolDenied,
		approvalTimeoutMs: config.toolApprovalTimeoutMs,
	});
	const defaultDevopsSafetyRules: readonly PermissionRule[] = config.devopsAutoApprovalPolicy
		? [
				{
					tool: "mcp_dokploy__*remove*",
					tier: "deny",
					reason: "Destructive Dokploy resource removal is blocked by default DevOps safety policy.",
				},
				{
					tool: "mcp_dokploy__*delete*",
					tier: "deny",
					reason: "Destructive Dokploy resource deletion is blocked by default DevOps safety policy.",
				},
				{
					tool: "mcp_dokploy__*destroy*",
					tier: "deny",
					reason: "Destructive Dokploy resource destruction is blocked by default DevOps safety policy.",
				},
				{
					tool: "mcp_dokploy__*prune*",
					tier: "deny",
					reason: "Destructive Dokploy pruning is blocked by default DevOps safety policy.",
				},
				{
					tool: "vps_exec",
					tier: "ask",
					reason: "Remote VPS command execution requires explicit human approval.",
				},
				{
					tool: "dokploy_redeploy",
					tier: "ask",
					reason: "Dokploy redeploy requires explicit human approval.",
				},
				{
					tool: "dokploy_reload_application",
					tier: "ask",
					reason: "Dokploy application reload requires explicit human approval.",
				},
				{
					tool: "dokploy_update_env",
					tier: "ask",
					reason: "Updating Dokploy environment variables requires explicit human approval.",
				},
				{
					tool: "dokploy_control_service",
					tier: "ask",
					reason: "Starting or stopping a Dokploy service requires explicit human approval.",
				},
				{
					tool: "github_create_branch_and_commit",
					tier: "ask",
					reason: "Committing changes to a GitHub repository requires explicit human approval.",
				},
				{
					tool: "github_open_pr",
					tier: "ask",
					reason: "Opening a GitHub pull request requires explicit human approval.",
				},
				{
					tool: "github_comment",
					tier: "ask",
					reason: "Publishing a GitHub comment requires explicit human approval.",
				},
				{
					tool: "github_rerun_workflow",
					tier: "ask",
					reason: "Re-running a GitHub Actions workflow requires explicit human approval.",
				},
			]
		: [];
	const effectivePermissionPolicy: PermissionPolicyConfig = {
		defaultTier: options.permissionPolicy?.defaultTier ?? envPolicy.defaultTier ?? "allow",
		approvalTimeoutMs:
			options.permissionPolicy?.approvalTimeoutMs ?? envPolicy.approvalTimeoutMs ?? config.toolApprovalTimeoutMs,
		rules: [...(options.permissionPolicy?.rules ?? []), ...(envPolicy.rules ?? []), ...defaultDevopsSafetyRules],
	};

	const registryManager = new HarnessRegistryManager();

	// Install isolated core extensions in deterministic order:
	// guard-shaping runs before capture-telemetry so telemetry observes blocked, redacted & offloaded diagnostics.
	const basePrompt = options.staticSystemPrompt ?? DEFAULT_STATIC_SYSTEM_PROMPT;
	const improvementStore = new ImprovementStore(config.improvementsDir, now);
	const effectivePrompt =
		// Startup applies process-global surfaces: tenant-scoped actives are NOT loaded here
		// (they would leak across tenants); only tenantId === "*" records go global.
		options.applyActiveImprovements === false
			? basePrompt
			: composePrompt(basePrompt, improvementStore.activeAddenda({ tenantId: "*" }));
	registryManager.installCoreExtension(createCorePromptExtension({ staticSystemPrompt: effectivePrompt }));
	registryManager.installCoreExtension(
		createGuardShapingExtension({
			capabilities,
			toolPermissions: options.toolPermissions,
			maxToolOutputBytes: capabilities.maxToolOutputBytes,
			permissionPolicy: effectivePermissionPolicy,
			auditStore: permissionAuditStore,
			secretRedactionEnabled: config.secretRedactionEnabled,
			extraRedactionPatterns: options.security?.extraRedactionPatterns,
			readOnlyTools: options.security?.readOnlyTools,
			isReadOnlyTool: (toolName) => mcpRegistry.isToolReadOnly(toolName),
			isReadOnlyProfile: (profileName) => profileRegistry.isReadOnlyProfile(profileName),
			idempotencyLedger: toolIdempotencyLedger,
			taskScopedIdempotencyTools: options.security?.taskScopedIdempotencyTools,
			isUnsafeReplayTool: (toolName) => registryManager.isUnsafeReplayTool(toolName),
		}),
	);
	// Budget enforcement runs right after the guard: it vetoes a generation (via the gated Models below)
	// before any provider call, and meters per-tenant daily spend.
	const budgetGate = new BudgetGate();
	registryManager.installCoreExtension(
		createBudgetExtension({
			store: budgetStore,
			gate: budgetGate,
			limits: budgetLimits,
			now,
			estimateCostUsd: options.budget?.estimateCostUsd,
			onDiagnostic:
				options.budget?.onDiagnostic ??
				((diagnostic) => {
					process.stderr.write(`${JSON.stringify({ level: "warn", event: "budget_blocked", ...diagnostic })}\n`);
				}),
			onError: (error) => {
				process.stderr.write(
					`${JSON.stringify({ level: "error", event: "budget_check_failed", message: error instanceof Error ? error.message : String(error) })}\n`,
				);
			},
		}),
	);
	if (config.contextPruneEnabled || config.structuredCompactionEnabled) {
		registryManager.installCoreExtension(
			createContextPrunerExtension({
				pruneEnabled: config.contextPruneEnabled,
				thresholdChars: config.contextPruneThresholdChars,
				keepRecentToolResults: config.contextPruneKeepRecentTools,
				structuredCompactionEnabled: config.structuredCompactionEnabled,
				fastModel: capabilities.fastModel,
			}),
		);
	}
	registryManager.installCoreExtension(createCaptureTelemetryExtension(capabilities));
	let getTranscriptForHarvester: ((conversationId: string) => Promise<readonly TranscriptEntryView[]>) | undefined;
	const evalHarvester = new FrictionEvalHarvester({
		evalsDir: config.evalsDir,
		memory: capabilities.memory,
		appDb,
		minFrictionScore: config.evalHarvestMinFriction,
		now,
		getTranscript: async (conversationId) => (getTranscriptForHarvester ? getTranscriptForHarvester(conversationId) : []),
	});
	const attachSleepHarvester =
		options.improvements !== false && (config.appDbPath !== ":memory:" || options.config?.evalsDir !== undefined);
	const sleepCycle = createSleepCycleExtension({
		capabilities,
		consolidationGates: options.consolidationGates,
		skillForge,
		skillDojo,
		simLog,
		harvester: attachSleepHarvester ? evalHarvester : undefined,
		consolidationRetry: options.consolidationRetry,
	});
	registryManager.installCoreExtension(sleepCycle.extension);
	if (!options.embeddedChat) registryManager.installCoreExtension(createSkillsLoaderExtension(capabilities));
	if (!options.embeddedChat && config.toolSearchEnabled) {
		registryManager.installCoreExtension(createToolSearchExtension());
	}
	if (mcpRegistry.hasServers()) {
		registryManager.installCoreExtension(createMcpAdapterExtension({ mcpRegistry, registryManager }));
	}
	// Codemode last: its nested tool calls pass through every hook installed above (tenant guard, budget, capture).
	const codemode: CodemodeHandle | undefined = config.codemodeEnabled
		? createHeliosCodemode({
				memoryLimitBytes: config.codemodeMemoryMb * 1024 * 1024,
				inlineBudget: config.codemodeInlineBudget,
				maxWorkers: config.codemodeMaxWorkers,
				timeoutMs: config.codemodeTimeoutMs,
			})
		: undefined;
	if (codemode) registryManager.installCoreExtension(codemode.extension);
	// The verifier gates every answer, so it is installed last: its onYield task runs after all other hooks.
	const initialVerifierRubrics =
		options.probeSurfaceOverrides?.verifierRubrics ??
		(options.applyActiveImprovements === false ? [] : improvementStore.activeVerifierRubrics("*"));
	if (config.verifierEnabled) {
		registryManager.installCoreExtension(
			createVerifierExtension({
				fastModel: capabilities.fastModel,
				maxRevisions: config.verifierMaxRevisions,
				minAnswerCharsWithoutTools: config.verifierMinAnswerChars,
				...(initialVerifierRubrics.length > 0 ? { rubricAddenda: initialVerifierRubrics } : {}),
			}),
		);
	}

	// Register modular toggleable ToolPacks
	const memoryPack = createMemoryToolPack(capabilities.memory);
	const artifactPack = createArtifactToolPack(capabilities.artifacts);
	const domainBundle = createExampleDomainToolPack({ store: options.domainStore });

	registryManager.registerToolPack(memoryPack, { enabled: true });
	registryManager.registerToolPack(artifactPack, { enabled: true });
	registryManager.registerToolPack(domainBundle.pack, { enabled: true });
	registryManager.registerToolPack(createPlanToolPack(), { enabled: true });
	if (config.personalToolsEnabled) {
		registryManager.registerToolPack(createPersonalToolPack(personalStore), { enabled: true });
	}
	if (capabilities.fileSearch) {
		registryManager.registerToolPack(createFileSearchToolPack(capabilities.fileSearch), {
			enabled: true,
			deferred: config.fileSearchDeferred,
		});
	}

	const effectiveVpsSsh: VpsSshToolPackOptions | undefined =
		options.vpsSsh ??
		(config.vpsSshHost
			? {
					host: config.vpsSshHost,
					...(config.vpsSshUser ? { user: config.vpsSshUser } : {}),
					...(config.vpsSshPort !== undefined ? { port: config.vpsSshPort } : {}),
					...(config.vpsSshKeyPath ? { privateKeyPath: config.vpsSshKeyPath } : {}),
					...(config.vpsSshKnownHostsPath ? { knownHostsPath: config.vpsSshKnownHostsPath } : {}),
					strictHostKeyChecking: config.vpsSshStrictHostKeyChecking,
					commandTimeoutMs: config.vpsSshTimeoutMs,
				}
			: undefined);
	if (effectiveVpsSsh) {
		registryManager.registerToolPack(createVpsSshToolPack(effectiveVpsSsh), { enabled: true });
	}

	const effectiveGitHub: GitHubToolPackOptions | undefined =
		options.github ??
		(config.githubToken
			? {
					token: config.githubToken,
					...(config.githubApiUrl ? { apiBaseUrl: config.githubApiUrl } : {}),
					...(config.githubDefaultOwner ? { defaultOwner: config.githubDefaultOwner } : {}),
					...(config.githubAllowedRepos.length > 0 ? { allowedRepos: config.githubAllowedRepos } : {}),
				}
			: undefined);
	if (effectiveGitHub) {
		registryManager.registerToolPack(createGitHubToolPack(effectiveGitHub), { enabled: true });
	}

	const effectiveDokploy: DokployToolPackOptions | undefined =
		options.dokploy ??
		(config.dokployUrl && config.dokployApiKey
			? {
					baseUrl: config.dokployUrl,
					apiKey: config.dokployApiKey,
					timeoutMs: config.dokployTimeoutMs,
				}
			: undefined);
	if (effectiveDokploy) {
		registryManager.registerToolPack(createDokployToolPack(effectiveDokploy), { enabled: true });
	}

	if (config.subagentsEnabled) {
		const advisorClient =
			options.advisorClient ??
			(config.advisorModel && !config.useMockModels
				? createFastModelClient(catalog.models, config.advisorModel, {
						timeoutMs: config.fastModelTimeoutMs,
						maxRetries: config.fastModelMaxRetries,
						breakers: catalog.circuitBreakers,
					})
				: capabilities.fastModel);
		registryManager.registerToolPack(
			createSubagentToolPack({
				defaultModel: catalog.mainModel,
				...(config.subagentReadOnlyModel && !config.useMockModels
					? { readOnlyModel: config.subagentReadOnlyModel }
					: {}),
				advisorClient,
				maxDepth: config.subagentMaxDepth,
				maxTurns: config.subagentMaxTurns,
				maxParallel: config.subagentMaxParallel,
				timeoutMs: config.subagentTimeoutMs,
				profileRegistry,
				registryManager,
				auditStore: permissionAuditStore,
				capabilities,
				allowBackground: options.allowBackgroundSubagents ?? true,
			}),
			{ enabled: true },
		);
	}

	// Last, so a host pack named like a built-in pack replaces it, as `extraToolPacks` documents.
	for (const pack of options.extraToolPacks ?? []) {
		registryManager.registerToolPack(pack, { enabled: true });
	}

	// Apply active per-tool guidance overrides (preserving deterministic extension order)
	const initialToolGuidance =
		options.probeSurfaceOverrides?.toolGuidance ??
		(options.applyActiveImprovements === false ? new Map<string, string>() : improvementStore.activeToolGuidance("*"));
	if (initialToolGuidance.size > 0) {
		registryManager.applyToolGuidanceOverrides(initialToolGuidance);
	}

	const wakeScheduler = options.wakeScheduler ?? new NodeWakeScheduler({ now });

	const traceExporter =
		!options.telemetry && config.traceExportPath
			? new JsonlTraceExporter({
					filePath: config.traceExportPath,
					maxBytes: config.traceExportMaxBytes,
					now,
					onError: (error) =>
						process.stderr.write(
							`${JSON.stringify({ level: "warn", event: "trace_export_failed", message: error instanceof Error ? error.message : String(error) })}
`,
						),
				})
			: undefined;

	const telemetryAdapter = options.telemetry ?? traceExporter;
	let hostRuntime: HostRuntime;
	try {
		hostRuntime = await HostRuntime.open({
			piDbPath: config.piDbPath,
			tablePrefix: "pi_",
			models: createBudgetGatedModels(catalog.models, budgetGate),
			registry: registryManager.getRegistry(),
			// Main-model timeout + durable retry/backoff live in Pi Durable's settings (no extra wrapper = no double retry).
			settings: buildHarnessSettings(config),
			// Default maxTurns for conversations/forks that don't set one.
			conversationCreated: createDefaultMaxTurnsInitializer(config.defaultMaxTurns),
			wakeScheduler,
			now,
			...(telemetryAdapter ? { telemetry: telemetryAdapter } : {}),
			autoResume: options.autoResume ?? true,
		});
	} catch (error) {
		traceExporter?.close();
		appDb.close();
		throw error;
	}

	const conversationSvc = new ConversationService({
		hostRuntime,
		registryManager,
		capabilities,
		defaultModel: catalog.mainModel,
		models: catalog.models,
		budgetStore,
		mcpRegistry,
		permissionAuditStore,
		profileRegistry,
		sleepCycleTask: sleepCycle.SleepCycleTask,
		signals: [ApprovalDecisionSignal, ToolGateApprovalSignal],
		now,
		...(options.exposeFailureDetail ? { exposeFailureDetail: true } : {}),
		...(options.customProvider?.apiKey ? { providerApiKey: options.customProvider.apiKey } : {}),
		onClose: () => {
			appDb.close();
		},
	});
	getTranscriptForHarvester = (conversationId) => conversationSvc.getTranscript(conversationId);

	const schedulerOverrides = options.sleepCycleScheduler === false ? undefined : options.sleepCycleScheduler;
	const sleepCycleScheduler = new SleepCycleScheduler({
		intervalMs: config.sleepCycleIntervalMs,
		enabled: config.sleepCycleSchedulerEnabled && options.sleepCycleScheduler !== false,
		now,
		...schedulerOverrides,
		harness: conversationSvc,
		memory: capabilities.memory,
		appDb,
	});
	sleepCycleScheduler.start();

	let retention: RetentionService | undefined;
	if (config.retentionEnabled && options.retention !== false && config.appDbPath !== ":memory:") {
		const retentionLogger = createLogger({ base: { component: "retention" } });
		retention = new RetentionService({
			appDb,
			evalsDir: config.evalsDir,
			now,
			intervalMs: config.retentionIntervalMs,
			...options.retention,
			policy: {
				permissionAuditDays: config.retentionPermissionAuditDays,
				toolInvocationDays: config.retentionToolInvocationDays,
				runTelemetryDays: config.retentionRunTelemetryDays,
				budgetEventDays: config.retentionBudgetEventDays,
				budgetDailyDays: config.retentionBudgetDailyDays,
				artifactDays: config.retentionArtifactDays,
				toolIdempotencyDays: config.retentionToolIdempotencyDays,
				stagedEvalDays: config.retentionStagedEvalDays,
				// Field-by-field: a partial override must not reset the other configured windows to defaults.
				...(options.retention ? options.retention.policy : undefined),
			},
			onReport:
				options.retention?.onReport ??
				((report) => {
					if (report.totalDeleted > 0 || report.errors.length > 0) {
						retentionLogger.info("retention_sweep", { deleted: report.deleted, errors: report.errors });
					}
				}),
			onError:
				options.retention?.onError ?? ((error) => retentionLogger.warn("retention_error", { error: serializeError(error) })),
		});
		retention.start();
	}

	let improvements: ImprovementService | undefined;
	let improvementScheduler: ImprovementScheduler | undefined;
	if (options.improvements !== false) {
		const improvementOptions = options.improvements ?? {};
		const proposer =
			improvementOptions.proposer ??
			(capabilities.fastModel
				? new FastModelProposer(capabilities.fastModel)
				: { propose: async () => [] });
		const composer = improvementOptions.composer ?? new ContrastiveComposer(capabilities.fastModel);
		// Probes are fully isolated harnesses (in-memory databases, no scheduler, no nested loop) over the same models.
		const probeFactory = async (systemPrompt: string, surface?: ProbeSurfaceOverride) => {
			// Filter tenant-scoped actives to the RUN tenant (plus global "*"): a probe for
			// tenant A must never be measured on tenant B's guidance/rubrics.
			const runTenantId = surface?.tenantId;
			const toolGuidance = new Map(improvementStore.activeToolGuidance(runTenantId));
			const verifierRubrics = [...improvementStore.activeVerifierRubrics(runTenantId)];
			if (surface?.addendum && surface.target === "tool-guidance" && surface.toolName) {
				const prev = toolGuidance.get(surface.toolName);
				toolGuidance.set(surface.toolName, prev ? `${prev}\n${surface.addendum}` : surface.addendum);
			} else if (surface?.addendum && surface.target === "verifier-rubric") {
				verifierRubrics.push(surface.addendum);
			}

			// Skill-draft probes need the draft loadable by name without touching the real
			// catalog: build an isolated temp skills dir mirroring the active catalog
			// (symlinks preferred, copy fallback; `_proposed` excluded), stage the draft
			// there as evaluating/eval-staged, and delete the temp dir on probe close.
			let tempSkillsDir: string | undefined;
			let skillDraftOverride: { readonly skillName: string; readonly addendum: string } | undefined;
			if (surface?.target === "skill-draft" && surface.skillName && surface.addendum) {
				const safeSkillName = sanitizeSkillName(surface.skillName);
				if (safeSkillName && capabilities.skillsDir && fs.existsSync(capabilities.skillsDir)) {
					tempSkillsDir = fs.mkdtempSync(path.join(os.tmpdir(), "helios-probe-skills-"));
					for (const entry of fs.readdirSync(capabilities.skillsDir, { withFileTypes: true })) {
						if (entry.name === PROPOSED_SKILLS_DIRNAME) continue;
						const src = path.resolve(path.join(capabilities.skillsDir, entry.name));
						const dest = path.join(tempSkillsDir, entry.name);
						try {
							fs.symlinkSync(src, dest, entry.isDirectory() ? "junction" : "file");
						} catch {
							fs.cpSync(src, dest, { recursive: true });
						}
					}
					const draftDir = path.join(tempSkillsDir, safeSkillName);
					// If the catalog already has a skill of this name, the loop above symlinked
					// (or copied) it into the temp dir; writing through that symlink would
					// overwrite the REAL catalog SKILL.md. Replace the entry with a fresh dir.
					try {
						if (fs.lstatSync(draftDir).isSymbolicLink()) fs.unlinkSync(draftDir);
					} catch {
						// no pre-existing entry
					}
					fs.mkdirSync(draftDir, { recursive: true });
					fs.writeFileSync(
						path.join(draftDir, "SKILL.md"),
						renderProbeSkillDraft(surface.addendum, safeSkillName),
						"utf8",
					);
					skillDraftOverride = { skillName: safeSkillName, addendum: surface.addendum };
				}
			}

			let probe: Awaited<ReturnType<typeof bootstrapHarness>>;
			try {
				probe = await bootstrapHarness({
					...options,
					budgetStore,
					improvements: false,
					improvementScheduler: false,
					applyActiveImprovements: false,
					staticSystemPrompt: systemPrompt,
					probeSurfaceOverrides: {
						...(toolGuidance.size > 0 ? { toolGuidance } : {}),
						...(verifierRubrics.length > 0 ? { verifierRubrics } : {}),
						...(skillDraftOverride ? { skillDraft: skillDraftOverride } : {}),
					},
					sleepCycleScheduler: false,
					retention: false,
					autoResume: false,
					wakeScheduler: undefined,
					capabilities: {
						skillsDir: tempSkillsDir ?? capabilities.skillsDir,
						maxToolOutputBytes: capabilities.maxToolOutputBytes,
						...(capabilities.fileSearch ? { fileSearch: capabilities.fileSearch } : {}),
					},
					config: {
						...config,
						piDbPath: ":memory:",
						appDbPath: ":memory:",
						sleepCycleSchedulerEnabled: false,
						improvementSchedulerEnabled: false,
						improvementsDir: config.improvementsDir,
					},
				});
			} catch (error) {
				if (tempSkillsDir) removeProbeSkillsDir(tempSkillsDir);
				throw error;
			}
			return {
				runner: new ReplayEvalRunner({
					harness: probe.harness,
					testModel: probe.testModel,
					...(config.useMockModels ? {} : { judge: capabilities.fastModel }),
				}),
				close: async () => {
					try {
						await probe.close();
					} finally {
						if (tempSkillsDir) removeProbeSkillsDir(tempSkillsDir);
					}
				},
			};
		};
		improvements = new ImprovementService({
			store: improvementStore,
			simLog,
			lessonLedger,
			evalsDir: config.evalsDir,
			basePrompt,
			applyPrompt: (prompt) => registryManager.replaceExtension(createCorePromptExtension({ staticSystemPrompt: prompt })),
			applyToolGuidance: (guidanceByTool) => registryManager.applyToolGuidanceOverrides(guidanceByTool),
			applyVerifierRubric: (rubrics) => {
				if (!config.verifierEnabled) return;
				registryManager.replaceExtension(
					createVerifierExtension({
						fastModel: capabilities.fastModel,
						maxRevisions: config.verifierMaxRevisions,
						minAnswerCharsWithoutTools: config.verifierMinAnswerChars,
						...(rubrics.length > 0 ? { rubricAddenda: rubrics } : {}),
					}),
				);
			},
			applySkillDrafts: (records) => {
				if (records.length === 0) return;
				for (const rec of records) {
					if (!rec.skillName) continue;
					try {
						proposeSkillDrafts(
							capabilities.skillsDir,
							[{ suggestedSkillName: rec.skillName, draftSkillMarkdown: rec.addendum, id: rec.id }],
							{
								provenance: {
									tenantId: rec.tenantId ?? "*",
									source: `self-improve:${rec.id}`,
									proposedAt: rec.decidedAt ?? now(),
								},
							},
						);
					} catch {
						// Best effort skill draft staging
					}
				}
			},
			improver: new SelfImprover({
				store: improvementStore,
				simLog,
				lessonLedger,
				probeFactory,
				proposer,
				composer,
				fastModel: capabilities.fastModel,
				basePrompt,
				gate: { toolErrorTolerance: config.improvementToolErrorTolerance, ...improvementOptions.gate },
				...(improvementOptions.maxCandidates ? { maxCandidates: improvementOptions.maxCandidates } : {}),
				samples: improvementOptions.samples ?? config.improvementProbeSamples,
			}),
		});

		const impSchedOverrides = options.improvementScheduler === false ? undefined : options.improvementScheduler;
		improvementScheduler = new ImprovementScheduler({
			appDb,
			improvements,
			evalsDir: config.evalsDir,
			harvester: evalHarvester,
			budgetStore,
			enabled: config.improvementSchedulerEnabled && options.improvementScheduler !== false,
			intervalMs: config.improvementSchedulerIntervalMs,
			minNewEpisodes: config.improvementMinNewEpisodes,
			minFrictionScore: config.evalHarvestMinFriction,
			dailyMaxCostUsd: config.improvementDailyMaxCostUsd,
			autoPromoteMode: config.improvementAutoPromoteMode,
			canaryRuns: config.improvementCanaryRuns,
			now,
			...impSchedOverrides,
		});
		improvementScheduler.start();
	}

	return {
		config,
		harness: conversationSvc,
		capabilities,
		testModel: catalog.testModel,
		domainStore: domainBundle.store,
		personalStore,
		profileRegistry,
		appDb,
		simLog,
		lessonLedger,
		evalHarvester,
		skillForge,
		skillDojo,
		wakeScheduler,
		budgetStore,
		budgetLimits,
		circuitBreakers: catalog.circuitBreakers,
		sleepCycleScheduler,
		...(retention ? { retention } : {}),
		...(codemode ? { codemode } : {}),
		...(improvements ? { improvements } : {}),
		...(improvementScheduler ? { improvementScheduler } : {}),
		...(traceExporter ? { traceExporter } : {}),
		permissionAuditStore,
		toolIdempotencyLedger,
		mcpRegistry,
		close: async () => {
			improvementScheduler?.dispose();
			await Promise.race([
				improvementScheduler?.idle().catch(() => undefined) ?? Promise.resolve(),
				new Promise<void>((resolve) => setTimeout(resolve, 5_000).unref()),
			]);
			sleepCycleScheduler.dispose();
			// In-flight sleep cycles must settle before the app database closes underneath their marker writes.
			await Promise.race([
				sleepCycleScheduler.idle().catch(() => undefined),
				new Promise<void>((resolve) => setTimeout(resolve, 5_000).unref()),
			]);
			retention?.dispose();
			// An in-flight sweep must finish before the app database is closed underneath it.
			await retention?.idle();
			try {
				await conversationSvc.close();
			} finally {
				await mcpRegistry.close().catch(() => undefined);
				await codemode?.close();
				traceExporter?.close();
			}
		},
	};
}

// Operations: health probes and structured logging
export {
	createHealthChecker,
	readPackageVersion,
	type HealthChecker,
	type HealthCheckerOptions,
	type HealthCheckResult,
	type ImprovementHealthSummary,
	type LivenessReport,
	type ReadinessReport,
} from "./health.js";
export {
	DEFAULT_RETENTION_INTERVAL_MS,
	DEFAULT_RETENTION_POLICY,
	RetentionService,
	type RetentionPolicy,
	type RetentionReport,
	type RetentionServiceOptions,
} from "./runtime/retention.js";
export { createLogger, resolveLogLevel, type LogLevel, type LogFields, type Logger, type LoggerOptions } from "./logger.js";

// Budgets & model resilience
export {
	BudgetGate,
	BudgetStore,
	budgetLimitsFromConfig,
	createFastModelBudget,
	evaluateBudget,
	FastModelBudgetExceededError,
	UNLIMITED_BUDGET,
	type FastModelBudget,
	type FastModelBudgetOptions,
	type BudgetEventRecord,
	type BudgetLimits,
	type BudgetViolation,
	type SpendTotals,
	type UsageRecord,
} from "./runtime/budget.js";
export { type BudgetDiagnostic } from "./extensions/budget.ext.js";
export {
	AllModelsFailedError,
	assertProductionModelSafety,
	buildHarnessSettings,
	CircuitBreaker,
	CircuitOpenError,
	classifyError,
	MockModelsInProductionError,
	ModelTimeoutError,
	ProviderCircuitBreakers,
	withRetry,
	withTimeout,
	type CircuitState,
	type ClassifiedError,
	type ErrorKind,
	type ModelSafetyConfig,
	type ResilienceEvent,
} from "./runtime/resilience.js";
export { createFastModelClient, type FastModelClientOptions } from "./runtime/model-catalog.js";

// Public Pi-free exports
export {
	// Config
	loadConfig,
	parseModelSpec,
	type AppConfig,
	// Contracts
	ADMIN_PERMISSIONS,
	DEFAULT_PERMISSIONS,
	hasPermission,
	validateTenantContext,
	type TenantContext,
	type AppCapabilities,
	type ArtifactMetadata,
	type ArtifactReadResult,
	type ArtifactStore,
	type FastModelClient,
	type FileContentSearchOptions,
	type FileFindOptions,
	type FileIndexDatasetSummary,
	type FileIndexMapResult,
	type FileMatchHit,
	type FileSearchHealth,
	type FileSearchMode,
	type FileSearchResult,
	type FileSearchScope,
	type FileSearchService,
	type FileSymbolDefOptions,
	type FileSymbolInfo,
	type FrictionSignal,
	type FrictionSignalKind,
	type LongTermMemory,
	type MemoryKind,
	type MemoryMutationOp,
	type MemorySearchResult,
	type MemoryService,
	type MemoryStatus,
	type MidTermEpisode,
	type RunTelemetryRecord,
	type SkillHealthMetric,
	type SkillRunOutcomeRecord,
	type TelemetryStore,
	type ToolInvocationMetric,
	type ToolTraceItem,
	type AgentProfileSummary,
	type ConversationInfo,
	type ConversationMode,
	type CreateConversationInput,
	type HarnessEvent,
	type HarnessPort,
	type LiveStatusView,
	type ModelSpec,
	type PendingApproval,
	type SettledSubmission,
	type SideQuestionAnswer,
	type SignalDeliveryInput,
	type SignalDeliveryResult,
	type SpeculateConversationOptions,
	type SpeculateConversationResult,
	type SpeculativeBranchOutcome,
	type SpeculativeCandidate,
	type SubmissionHandle,
	type SubmitMessageInput,
	type TaskSettlementView,
	type ThinkingLevelSetting,
	type ToolPackSummary,
	type ToolSlotView,
	type TranscriptEntryView,
	type UsageBucketView,
	type UsageSummaryView,
	// Transport
	createHttpServer,
	type WebhookIngressOptions,
	// Runtime utilities (Pi-free interfaces only)
	SingleWriterLockError,
	NodeWakeScheduler,
	ManualWakeScheduler,
	type WakeScheduler,
	type WakeState,
	type RecordedModelRequest,
	type ScriptedTurnOutput,
	type TestModelController,
	type TestModelHandler,
	// Memory & Learning
	AppDatabase,
	type AppDatabaseOptions,
	SqliteMemoryService,
	SqliteArtifactStore,
	SqliteTelemetryStore,
	detectFrictionSignals,
	computeRunOutcomeRating,
	type FrictionAnalysisInput,
	type FrictionAnalysisResult,
	DEFAULT_CONSOLIDATION_GATES,
	MemoryConsolidator,
	type ConsolidationGateConfig,
	type ConsolidationPlan,
	type ConsolidationReport,
	type ProposedConsolidationOp,
	type RejectedProposal,
	SkillForge,
	type MinedWorkflow,
	type SkillForgeOptions,
	SkillDojo,
	type SkillDojoEvaluation,
	type SkillDojoOptions,
	SleepCycleScheduler,
	type SleepCycleSchedulerOptions,
	type SleepTickReport,
	type SleepSchedulerTimer,
	type PendingEpisodeScope,
	promoteProposedSkill,
	rejectProposedSkill,
	listProposedSkills,
	proposeSkillDrafts,
	gateProposedSkillWithEval,
	sweepEvalStagedSkills,
	sanitizeSkillName,
	parseSkillFrontmatter,
	loadSkillFrontmatter,
	type SkillFrontmatterParse,
	PROPOSED_SKILLS_DIRNAME,
	type SkillEvalGateResult,
	ImprovementScheduler,
	type CanaryRollbackAlert,
	type ImprovementAutoPromoteMode,
	type ImprovementSchedulerOptions,
	type ImprovementSchedulerStatus,
	type ImprovementTickReport,
	SimLog,
	type SimLogEntry,
	type SimLogEntryInput,
	type SimLogOutcome,
	type SimLogSummary,
	// Skills catalog helpers
	loadSkillCatalog,
	formatFrozenSkillsIndex,
	readSkillBody,
	buildFrozenCoreMemoryPatch,
	refreshFrozenCoreMemory,
	buildFrozenSkillsIndexPatch,
	refreshFrozenSkillsIndex,
	type FrozenCoreMemoryPatch,
	type FrozenSkillsIndexPatch,
	type SkillFrontmatter,
	// Domain test double
	InMemoryDomainStore,
	type DomainRecord,
	type DomainStore,
	type InMemoryDomainStoreHooks,
	// Defaults
	DEFAULT_STATIC_SYSTEM_PROMPT,
	DEFAULT_TOOL_PERMISSIONS,
	DEFAULT_READ_ONLY_TOOLS,
	// Security & Permission Policy
	redactSecrets,
	DEFAULT_SECRET_PATTERNS,
	type SecretPattern,
	type SecretRedactionOptions,
	type SecretRedactionResult,
	PermissionAuditStore,
	ToolIdempotencyLedger,
	hashToolArgs,
	canonicalJson,
	type ToolIdempotencyKey,
	type ToolIdempotencyStatus,
	type ToolIdempotencyRecord,
	type ToolIdempotencyClaimResult,
	type ToolIdempotencyLedgerOptions,
	evaluatePermissionPolicy,
	matchesToolPattern,
	buildPermissionPolicyFromEnv,
	DEFAULT_TOOL_GATE_APPROVAL_TIMEOUT_MS,
	type PermissionTier,
	type PermissionRule,
	type PermissionPolicyConfig,
	type PermissionDecision,
	type PermissionAuditEntry,
	// Subagents, Profiles & Advisor
	createSubagentToolPack,
	narrowSubagentPermissions,
	type SubagentProfile,
	type SubagentToolPackOptions,
	AgentProfileRegistry,
	createDefaultAgentProfileRegistry,
	DEFAULT_AGENT_PROFILES,
	resolveProfileMemoryUserId,
	type AgentProfileConfig,
	type DefaultAgentProfileRegistryOptions,
	// Personal Assistant & DevOps ToolPacks
	SqlitePersonalStore,
	createPersonalToolPack,
	PERSONAL_READ_ONLY_TOOLS,
	PERSONAL_TOOL_PERMISSIONS,
	type PersonalTask,
	type PersonalNote,
	type PersonalReminder,
	type DailyBriefing,
	type PersonalTaskStatus,
	type PersonalTaskPriority,
	type PersonalReminderStatus,
	createVpsSshToolPack,
	validateSafeExecCommand,
	VPS_READ_ONLY_TOOLS,
	VPS_TOOL_PERMISSIONS,
	type VpsSshToolPackOptions,
	type SshExecutor,
	type SshExecOptions,
	type SshExecResult,
	type CommandSafetyResult,
	createGitHubToolPack,
	GITHUB_READ_ONLY_TOOLS,
	GITHUB_TOOL_PERMISSIONS,
	type GitHubToolPackOptions,
	createDokployToolPack,
	DOKPLOY_READ_ONLY_TOOLS,
	DOKPLOY_TOOL_PERMISSIONS,
	type DokployToolPackOptions,
	// MCP Adapter & Deferred Discovery
	McpRegistry,
	HttpMcpTransport,
	StdioMcpTransport,
	formatMcpToolName,
	parseMcpServersEnv,
	validateMcpServerUrl,
	syncMcpServerToolsToRegistry,
	type StdioMcpTransportOptions,
	type McpTransport,
	type McpServerConfig,
	type McpServerSummary,
	type McpToolDescriptor,
	type McpToolAnnotations,
	type McpToolCallResult,
	type McpContentItem,
	type McpJsonRpcRequest,
	type McpJsonRpcResponse,
	// Context Pruning
	pruneMessagesForContext,
	type PruneContextResult,
	// Planning
	createPlanToolPack,
	PLAN_LIMITS,
	renderPlan,
	unfinishedSteps,
	// Indexed File Search (XERJ / local workspace)
	XerjFileSearchService,
	XerjRequestError,
	formatXerjScopePrefix,
	MAX_NODE_TIMER_MS,
	sanitizeXerjIndexSlug,
	validateXerjBaseUrl,
	normalizePathPrefix,
	LocalWorkspaceFileSearchService,
	matchGlob,
	FallbackFileSearchService,
	createFileSearchToolPack,
	formatFileFindOutput,
	formatFileSearchOutput,
	formatFileSymbolDefOutput,
	formatFileIndexMapOutput,
	type XerjFileSearchOptions,
	type XerjScopeMode,
	type LocalWorkspaceFileSearchOptions,
	type FallbackFileSearchOptions,
	type FileSearchToolPackOptions,
	// Evals & gated self-improvement
	ReplayEvalRunner,
	FrictionEvalHarvester,
	listStagedEvals,
	getStagedEval,
	promoteStagedEval,
	deleteStagedEval,
	normalizePromptHash,
	STAGED_EVALS_DIRNAME,
	loadEvalSet,
	parseEvalCases,
	buildEvalCaseFromTranscript,
	redactForEval,
	readBaseline,
	writeBaseline,
	checkAgainstBaseline,
	EvalSetError,
	ImprovementStore,
	ImprovementService,
	ImprovementError,
	SelfImprover,
	ContrastiveComposer,
	buildTrajectoryContrasts,
	candidateDestinationKey,
	mergeSampleResults,
	deterministicDeduplicatedMerge,
	LessonLedger,
	FastModelProposer,
	StaticProposer,
	evaluateGate,
	lintAddendum,
	composePrompt,
	composeVerifierPrompt,
	ADDENDUM_LIMITS,
	IMPROVEMENT_TARGETS,
	type FrictionEvalHarvesterOptions,
	type HarvestReport,
	type StagedEvalMetadata,
	type StagedEvalRecord,
	type EvalBaseline,
	type RegressionReport,
	type ImprovementRecord,
	type ImprovementStatus,
	type CanaryMonitorState,
	type ImprovementRunMode,
	type ImprovementRunReport,
	type ProbeSurfaceOverride,
	type RunImprovementOptions,
	type CandidateDraft,
	type CandidateScope,
	type CandidateProposer,
	type ImprovementTarget,
	type LintAddendumOptions,
	type ComposedCandidate,
	type SurvivingCandidate,
	type TrajectoryContrast,
	type ImprovementLesson,
	type RecordLessonInput,
	type GateVerdict,
	aggregateParetoMetrics,
	comparePareto,
	type EvalCase,
	type EvalCaseResult,
	type EvalSeedTurn,
	type EvalSplit,
	type EvalSuiteResult,
	type ParetoComparison,
	type ParetoMetrics,
};
