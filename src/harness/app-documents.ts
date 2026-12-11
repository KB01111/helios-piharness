import type { JsonObject } from "@earendil-works/pi-durable";
import { defineDoc } from "@earendil-works/pi-durable";
import type { LongTermMemory, MemoryService, TelemetryStore } from "../contracts/app-capabilities.js";
import type { PendingApproval } from "../contracts/harness-port.js";
import type { TenantContext } from "../contracts/tenant-context.js";
import {
	formatFrozenSkillsIndex,
	loadSkillCatalog,
	type SkillFrontmatter,
} from "../extensions/skills-loader.ext.js";
import { formatMemoryLine, renderUntrustedMemoryBlock } from "../memory/sanitize.js";

/**
 * Typed Pi Durable Documents committed atomically alongside the conversation
 * transcript. All app-level durable metadata lives here so restarts and forks
 * inherit exact state atomically.
 */

export type ConversationMetaState = {
	tenant: {
		tenantId: string;
		userId: string;
		permissions: string[];
		workspaceId: string | null;
		metadata: Record<string, string | number | boolean | null> | null;
	};
	createdAt: number;
	/**
	 * Session-start frozen snapshot of active Core Memory.
	 * Never mutated during an active session so the system prompt prefix
	 * stays byte-identical across turns (preserving provider KV caches).
	 */
	frozenCoreMemory: string;
	frozenCoreMemoryAt: number;
	/**
	 * Session-start frozen snapshot of enabled progressive-disclosure skills index.
	 */
	frozenSkillsIndex: string;
	enabledToolPacks: string[];
	forkedFrom: {
		conversationId: string;
		entryId: string;
	} | null;
	/** Nesting depth for task-owned subagent conversations (0 for top-level conversations). */
	subagentDepth?: number;
	/** Parent conversation ID when this conversation was spawned by a subagent tool. */
	parentConversationId?: string | null;
	/** Active agent profile name (e.g. "personal", "devops-triage", "devops-ops"). */
	profile?: string | null;
	/** Optional allowlist of MCP server names accessible in this conversation (null/undefined = all). */
	allowedMcpServers?: string[] | null;
	/** Optional distinct userId namespace used for memory reads/writes (e.g. "user:devops"). */
	memoryUserId?: string | null;
};

export const ConversationMetaDoc = defineDoc<ConversationMetaState>({
	kind: "app.conversation-meta",
	version: 1,
	scope: "conversation",
	history: "rewindable",
	fork: "asOf",
	initial: () => ({
		tenant: {
			tenantId: "default",
			userId: "anonymous",
			permissions: [],
			workspaceId: null,
			metadata: null,
		},
		createdAt: 0,
		frozenCoreMemory: "",
		frozenCoreMemoryAt: 0,
		frozenSkillsIndex: "",
		enabledToolPacks: [],
		forkedFrom: null,
		subagentDepth: 0,
		parentConversationId: null,
		profile: null,
		allowedMcpServers: null,
		memoryUserId: null,
	}),
	checkpointWhen: (_value, _ops, info) => info.deltasSinceBase >= 16,
});

export interface PendingApprovalsState extends JsonObject {
	items: Record<
		string,
		{
			taskId: string;
			conversationId: string;
			callId: string;
			toolName: string;
			action: string;
			summary: string;
			signalName: string;
			signalKey: string;
			createdAt: number;
		}
	>;
}

export const PendingApprovalsDoc = defineDoc<PendingApprovalsState>({
	kind: "app.pending-approvals",
	version: 1,
	scope: "conversation",
	history: "latest",
	fork: "initial",
	initial: () => ({ items: {} }),
	checkpointWhen: (_value, _ops, info) => info.deltasSinceBase >= 16,
});

export interface RunTelemetryDocState extends JsonObject {
	totalRunsCaptured: number;
	lastCapturedEntryId: number;
	sleepCyclesCompleted: number;
	lastSleepCycleAt: number;
}

export const RunTelemetryDoc = defineDoc<RunTelemetryDocState>({
	kind: "app.run-telemetry",
	version: 1,
	scope: "conversation",
	history: "latest",
	fork: "initial",
	initial: () => ({
		totalRunsCaptured: 0,
		lastCapturedEntryId: 0,
		sleepCyclesCompleted: 0,
		lastSleepCycleAt: 0,
	}),
	checkpointWhen: (_value, _ops, info) => info.deltasSinceBase >= 32,
});

export interface SideEffectRecord extends JsonObject {
	idempotencyKey: string;
	recordId: string;
	value: string;
	status: "staged" | "committed";
	updatedAt: number;
}

export interface PendingSideEffectsState extends JsonObject {
	records: Record<string, SideEffectRecord>;
}

export const PendingSideEffectsDoc = defineDoc<PendingSideEffectsState>({
	kind: "app.side-effects",
	version: 1,
	scope: "conversation",
	history: "latest",
	fork: "initial",
	initial: () => ({ records: {} }),
	checkpointWhen: (_value, _ops, info) => info.deltasSinceBase >= 16,
});

/**
 * Deterministically renders session-start Core Memory bullets.
 * Order follows the input (callers pass `getCoreMemory`'s stable ordering); formatting is stable so repeated
 * sessions with identical memory state render byte-identically.
 *
 * Memory text is untrusted (it originates from user text / assistant summaries), so every field is
 * sanitized at render time and the bullets are wrapped in a delimited "untrusted data, not instructions" block.
 */
export function formatFrozenCoreMemory(memories: readonly LongTermMemory[]): string {
	if (memories.length === 0) return "";
	return renderUntrustedMemoryBlock(
		memories.map((m) => formatMemoryLine(m)),
		[
			"Loaded at session start (frozen for prompt cache stability).",
			"Use `memory_search` to retrieve additional or recently updated memories on demand.",
		],
	);
}

export interface FrozenCoreMemoryPatch {
	readonly changed: boolean;
	readonly frozenCoreMemory: string;
	readonly frozenCoreMemoryAt: number;
}

/**
 * Pure helper to rebuild the frozen core memory (e.g. on conversation reset / compaction) so long
 * conversations do not run on a stale session-start snapshot.
 *
 * Idempotent and cache-friendly: when the rendered text is byte-identical to `current`, the patch is
 * `changed: false` and the ORIGINAL timestamp is kept, so callers can skip the document write and the
 * system prompt prefix stays untouched.
 */
export function buildFrozenCoreMemoryPatch(
	current: Pick<ConversationMetaState, "frozenCoreMemory" | "frozenCoreMemoryAt">,
	memories: readonly LongTermMemory[],
	nowMs: number,
): FrozenCoreMemoryPatch {
	const rendered = formatFrozenCoreMemory(memories);
	if (rendered === current.frozenCoreMemory) {
		return {
			changed: false,
			frozenCoreMemory: current.frozenCoreMemory,
			frozenCoreMemoryAt: current.frozenCoreMemoryAt,
		};
	}
	return { changed: true, frozenCoreMemory: rendered, frozenCoreMemoryAt: nowMs };
}

/** Loads the tenant's current core memory and builds the refresh patch (see `buildFrozenCoreMemoryPatch`). */
export async function refreshFrozenCoreMemory(
	memory: Pick<MemoryService, "getCoreMemory">,
	tenant: Pick<TenantContext, "tenantId" | "userId">,
	current: Pick<ConversationMetaState, "frozenCoreMemory" | "frozenCoreMemoryAt">,
	nowMs: number,
	options?: { readonly limit?: number },
): Promise<FrozenCoreMemoryPatch> {
	const memories = await memory.getCoreMemory(tenant.tenantId, tenant.userId, options?.limit);
	return buildFrozenCoreMemoryPatch(current, memories, nowMs);
}

export interface FrozenSkillsIndexPatch {
	readonly changed: boolean;
	readonly frozenSkillsIndex: string;
}

/**
 * Pure helper to rebuild the frozen skills index (e.g. on conversation reset / compaction)
 * so long-lived conversations pick up newly promoted or Skill-Dojo-disabled skills without
 * mutating the prompt prefix mid-session.
 *
 * Idempotent and KV-cache friendly: returns `changed: false` when byte-identical to `current`.
 */
export function buildFrozenSkillsIndexPatch(
	current: Pick<ConversationMetaState, "frozenSkillsIndex">,
	skills: readonly SkillFrontmatter[],
): FrozenSkillsIndexPatch {
	const rendered = formatFrozenSkillsIndex(skills);
	if (rendered === current.frozenSkillsIndex) {
		return { changed: false, frozenSkillsIndex: current.frozenSkillsIndex };
	}
	return { changed: true, frozenSkillsIndex: rendered };
}

/** Normalizes skill tags for matching: trimmed, lowercased, blanks dropped. */
export function normalizeSkillTags(skillTags: readonly string[] | undefined): string[] {
	return (skillTags ?? []).map((tag) => tag.trim().toLowerCase()).filter(Boolean);
}

/**
 * Filters a skill catalog by tags. `skillTags === undefined` means "no tag filter" (whole catalog);
 * any defined value — including an empty array — is a filter, so `[]` yields an empty catalog.
 * Tags are normalized via `normalizeSkillTags` on both sides so callers cannot drift.
 */
export function filterSkillCatalogByTags<T extends { readonly tags: readonly string[] }>(
	catalog: readonly T[],
	skillTags: readonly string[] | undefined,
): T[] {
	if (skillTags === undefined) return [...catalog];
	const wantedTags = new Set(normalizeSkillTags(skillTags));
	return catalog.filter((skill) => skill.tags.some((tag) => wantedTags.has(tag.trim().toLowerCase())));
}

/**
 * Loads the enabled skill catalog (filtering out Skill Dojo-disabled skills and optional profile tags)
 * and builds the refresh patch (see `buildFrozenSkillsIndexPatch`).
 */
export async function refreshFrozenSkillsIndex(
	telemetry: Pick<TelemetryStore, "listDisabledSkills">,
	skillsDir: string,
	tenantId: string,
	current: Pick<ConversationMetaState, "frozenSkillsIndex">,
	options?: { readonly skillTags?: readonly string[] },
): Promise<FrozenSkillsIndexPatch> {
	const disabledSkills = await telemetry.listDisabledSkills(tenantId);
	const catalog = loadSkillCatalog(skillsDir, disabledSkills);
	const filtered = filterSkillCatalogByTags(catalog, options?.skillTags);
	return buildFrozenSkillsIndexPatch(current, filtered);
}

export function serializeTenantForDoc(tenant: TenantContext): ConversationMetaState["tenant"] {
	return {
		tenantId: tenant.tenantId,
		userId: tenant.userId,
		permissions: [...tenant.permissions],
		workspaceId: tenant.workspaceId ?? null,
		metadata: tenant.metadata !== undefined ? { ...tenant.metadata } : null,
	};
}

export function deserializeTenantFromDoc(doc: Readonly<ConversationMetaState>): TenantContext {
	return {
		tenantId: doc.tenant.tenantId,
		userId: doc.tenant.userId,
		permissions: [...doc.tenant.permissions],
		...(doc.tenant.workspaceId !== null ? { workspaceId: doc.tenant.workspaceId } : {}),
		...(doc.tenant.metadata !== null ? { metadata: { ...doc.tenant.metadata } } : {}),
	};
}

export function listApprovalsFromDoc(doc: Readonly<PendingApprovalsState> | undefined): PendingApproval[] {
	if (!doc) return [];
	return Object.values(doc.items)
		.map((item) => ({ ...item }))
		.sort((a, b) => a.createdAt - b.createdAt);
}

// ── Durable plan (planning tool pack + verifier) ─────────────────────────────────────────────────────────

export type PlanStepStatus = "pending" | "in_progress" | "done" | "blocked";

export interface PlanStep extends JsonObject {
	id: string;
	title: string;
	status: PlanStepStatus;
	/** Required context when a step is `blocked`; optional result summary otherwise. */
	note: string;
}

export interface PlanDocState extends JsonObject {
	/** Bumped on every change, so a stale view is detectable. */
	revision: number;
	steps: PlanStep[];
}

/**
 * The agent's working plan for a multi-step task. Rewindable and copied as of the fork point, so forks (evals) and
 * restarts see exactly the plan that existed at that entry. It is never injected into the system prompt (that would
 * break the KV-cache prefix); the planning tools return the whole plan on every call instead.
 */
export const PlanDoc = defineDoc<PlanDocState>({
	kind: "app.plan",
	version: 1,
	scope: "conversation",
	history: "rewindable",
	fork: "asOf",
	initial: () => ({ revision: 0, steps: [] }),
	checkpointWhen: (_value, _ops, info) => info.deltasSinceBase >= 16,
});

// ── Answer verifier counters ─────────────────────────────────────────────────────────────────────────────

export interface VerifierDocState extends JsonObject {
	/** `run.first` of the run the revision budget below belongs to. */
	runFirst: number;
	/** Revisions the verifier already requested in that run. */
	revisions: number;
	checked: number;
	passed: number;
	revised: number;
	skipped: number;
	/** The check itself failed (model error, budget, bad JSON) and the answer was let through. */
	failedOpen: number;
}

export const VerifierDoc = defineDoc<VerifierDocState>({
	kind: "app.verifier",
	version: 1,
	scope: "conversation",
	history: "latest",
	fork: "initial",
	initial: () => ({ runFirst: 0, revisions: 0, checked: 0, passed: 0, revised: 0, skipped: 0, failedOpen: 0 }),
	checkpointWhen: (_value, _ops, info) => info.deltasSinceBase >= 32,
});

// ── Conversation mode (read-only Plan Mode vs Execute Mode) ──────────────────────────────────────────────

export interface ConversationModeState extends JsonObject {
	mode: "execute" | "plan";
	updatedAt: number;
}

/**
 * Runtime-enforced conversation mode (`"plan"` blocks mutating tools in `beforeTool`).
 * Rewindable so forks inherit the mode as of their fork point. Never injected into the
 * system prompt so the KV-cache prefix stays byte-identical across mode transitions.
 */
export const ConversationModeDoc = defineDoc<ConversationModeState>({
	kind: "app.conversation-mode",
	version: 1,
	scope: "conversation",
	history: "rewindable",
	fork: "asOf",
	initial: () => ({ mode: "execute", updatedAt: 0 }),
	checkpointWhen: (_value, _ops, info) => info.deltasSinceBase >= 16,
});
