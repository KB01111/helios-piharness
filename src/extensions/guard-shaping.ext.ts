import { contentText } from "@earendil-works/pi-ai";
import {
	defineExtension,
	defineSignal,
	hook,
	ToolTask,
	type Extension,
	type ToolExecutionResult,
} from "@earendil-works/pi-durable";
import { bool, obj, opt, str } from "@earendil-works/pi-schema";
import type { AppCapabilities } from "../contracts/app-capabilities.js";
import { hasPermission } from "../contracts/tenant-context.js";
import { ConversationMetaDoc, ConversationModeDoc, deserializeTenantFromDoc } from "../harness/app-documents.js";
import {
	evaluatePermissionPolicy,
	type PermissionAuditStore,
	type PermissionPolicyConfig,
} from "../security/permission-policy.js";
import { redactSecrets, type SecretPattern } from "../security/secret-redactor.js";
import { hashToolArgs, type ToolIdempotencyKey, type ToolIdempotencyLedger } from "../security/tool-idempotency.js";
import { isCustomIdempotencyTool } from "../tools/tool-pack.js";
import { DOKPLOY_READ_ONLY_TOOLS, DOKPLOY_TOOL_PERMISSIONS } from "../tools/dokploy.tools.js";
import { GITHUB_READ_ONLY_TOOLS, GITHUB_TOOL_PERMISSIONS } from "../tools/github.tools.js";
import { PERSONAL_READ_ONLY_TOOLS, PERSONAL_TOOL_PERMISSIONS } from "../tools/personal.tools.js";
import { VPS_READ_ONLY_TOOLS, VPS_TOOL_PERMISSIONS } from "../tools/vps-ssh.tools.js";

export const DEFAULT_TOOL_PERMISSIONS: Readonly<Record<string, string>> = {
	memory_search: "memory:read",
	memory_pin: "memory:write",
	memory_forget: "memory:write",
	artifact_read: "artifacts:read",
	skill_read: "skills:read",
	file_find: "files:read",
	file_search: "files:read",
	file_symbol_def: "files:read",
	file_index_map: "files:read",
	domain_lookup_record: "domain:read",
	domain_mutate_record: "domain:write",
	domain_request_approval: "domain:approve_request",
	subagent_delegate: "subagent:spawn",
	subagent_parallel: "subagent:spawn",
	subagent_start: "subagent:spawn",
	subagent_status: "subagent:spawn",
	advisor_consult: "advisor:consult",
	mcp_list_servers: "mcp:read",
	mcp_discover: "mcp:read",
	...PERSONAL_TOOL_PERMISSIONS,
	...VPS_TOOL_PERMISSIONS,
	...GITHUB_TOOL_PERMISSIONS,
	...DOKPLOY_TOOL_PERMISSIONS,
};

/** Built-in tools guaranteed not to mutate external or memory state (permitted in read-only Plan Mode). */
export const DEFAULT_READ_ONLY_TOOLS: ReadonlySet<string> = new Set([
	"memory_search",
	"artifact_read",
	"skill_read",
	"file_find",
	"file_search",
	"file_symbol_def",
	"file_index_map",
	"plan_set",
	"plan_update",
	"plan_view",
	"domain_lookup_record",
	"tool_search",
	"advisor_consult",
	"subagent_status",
	"mcp_list_servers",
	"mcp_discover",
	...PERSONAL_READ_ONLY_TOOLS,
	...VPS_READ_ONLY_TOOLS,
	...GITHUB_READ_ONLY_TOOLS,
	...DOKPLOY_READ_ONLY_TOOLS,
]);

/**
 * Typed Pi Durable signal delivered externally to approve or deny a tool call
 * parked at a three-tier `ask` permission gate in `beforeTool`.
 */
export const ToolGateApprovalSignal = defineSignal({
	name: "app.tool_gate.decision",
	version: 1,
	schema: obj({
		approved: bool(),
		reviewer: opt(str()),
		note: opt(str()),
	}),
});

const SPOOFED_TENANT_KEYS = new Set(["tenantId", "tenant_id", "userId", "user_id"]);

/** Internal sentinel used between beforeTool and afterTool to short-circuit committed idempotent replays cleanly. */
const IDEMPOTENT_REPLAY_SENTINEL = "__HELIOS_IDEMPOTENT_REPLAY_HIT__";
const NON_EXECUTED_DIAGNOSTICS = new Set(["blocked", "invalid_arguments", "tool_unavailable"]);
const CRASH_INTERRUPTED_DIAGNOSTICS = new Set(["interrupted", "restart_limit", "abandoned"]);

export interface GuardShapingExtensionOptions {
	readonly capabilities: AppCapabilities;
	/** Additional or overridden tool -> required permission mappings. */
	readonly toolPermissions?: Readonly<Record<string, string>>;
	/** Max UTF-8 bytes allowed in model-visible tool text output before offloading. Default: 6144 (6KB). */
	readonly maxToolOutputBytes?: number;
	/** Three-tier permission policy (`allow` | `ask` | `deny`). Default: allow (subject to RBAC). */
	readonly permissionPolicy?: PermissionPolicyConfig;
	/** SQLite audit & pending-gate-approval store (optional; enables durable audit log & `/approvals` surfacing). */
	readonly auditStore?: PermissionAuditStore;
	/** Scan and redact secrets/credentials in tool output before artifacts and LLM context (default true). */
	readonly secretRedactionEnabled?: boolean;
	/** Additional secret redaction patterns evaluated after the built-in set. */
	readonly extraRedactionPatterns?: readonly SecretPattern[];
	/** Extra read-only tool names permitted in read-only Plan Mode. */
	readonly readOnlyTools?: readonly string[];
	/** Dynamic read-only predicate (e.g. for read-only MCP tools or read-only subagent profiles). */
	readonly isReadOnlyTool?: (toolName: string, args: Readonly<Record<string, unknown>>) => boolean;
	/** Predicate returning true when a subagent profile runs in read-only Plan Mode. */
	readonly isReadOnlyProfile?: (profile: string) => boolean;
	/** Generic tool-execution idempotency ledger for `replay: "unsafe"` and mutating MCP tools. */
	readonly idempotencyLedger?: ToolIdempotencyLedger;
	/** Tools whose ledger keys follow the durable task instead of the provider's call ID. */
	readonly taskScopedIdempotencyTools?: readonly string[];
	/** Predicate returning true when a tool is declared `replay: "unsafe"`. */
	readonly isUnsafeReplayTool?: (toolName: string) => boolean;
	/** Optional extra tool names exempt from the generic ledger (manage their own idempotency doc). */
	readonly customIdempotencyTools?: readonly string[];
}

function truncateUtf8HeadTail(text: string, maxBytes: number): { head: string; tail: string } {
	const headBudget = Math.max(256, Math.floor(maxBytes * 0.65));
	const tailBudget = Math.max(128, Math.floor(maxBytes * 0.25));
	const buf = Buffer.from(text, "utf8");
	const head = buf.subarray(0, headBudget).toString("utf8");
	const tail = buf.subarray(Math.max(headBudget, buf.length - tailBudget)).toString("utf8");
	return { head, tail };
}

function summarizeArgs(
	args: Readonly<Record<string, unknown>> | undefined,
	extraPatterns?: readonly SecretPattern[],
): string {
	if (!args || Object.keys(args).length === 0) return "{}";
	try {
		// Approval summaries are persisted (pending approvals, audit log) and served over HTTP, so redact BEFORE truncating:
		// truncating first could cut a secret in half and defeat the pattern.
		const raw = redactSecrets(JSON.stringify(args), extraPatterns ? { extraPatterns } : undefined).text;
		return raw.length > 240 ? `${raw.slice(0, 237)}...` : raw;
	} catch {
		return "{...}";
	}
}

/**
 * Isolated Extension:
 * - Tenant-spoof defense (`tenantId`/`userId` args forbidden)
 * - Runtime-enforced Read-Only Plan Mode (`ConversationModeDoc.mode === "plan"`)
 * - RBAC permission enforcement (`DEFAULT_TOOL_PERMISSIONS` + dynamic MCP read/write)
 * - Three-tier Permission Policy (`allow` | `ask` | `deny`) with durable `beforeTool` approval parking & audit log
 * - Tool output secret redaction (before artifacts and before LLM context, including nested calls)
 * - 6KB tool output capping & artifact offloading
 */
export function createGuardShapingExtension(options: GuardShapingExtensionOptions): Extension {
	const { capabilities, permissionPolicy, auditStore, idempotencyLedger } = options;
	const permissionMap: Record<string, string> = {
		...DEFAULT_TOOL_PERMISSIONS,
		...options.toolPermissions,
	};
	const readOnlySet = new Set<string>([...DEFAULT_READ_ONLY_TOOLS, ...(options.readOnlyTools ?? [])]);
	const extraCustomIdempotency = new Set<string>(options.customIdempotencyTools ?? []);
	const maxBytes = options.maxToolOutputBytes ?? capabilities.maxToolOutputBytes ?? 6144;
	const secretRedactionEnabled = options.secretRedactionEnabled !== false;

	const isProfileReadOnly = (profile: unknown): boolean => {
		if (typeof profile !== "string") return false;
		if (options.isReadOnlyProfile) return options.isReadOnlyProfile(profile);
		return profile === "researcher" || profile === "reviewer" || profile === "devops-triage";
	};

	const isReadOnlyCall = (toolName: string, args: Readonly<Record<string, unknown>>): boolean => {
		if (readOnlySet.has(toolName)) return true;
		if (toolName === "subagent_delegate" || toolName === "subagent_start") {
			return isProfileReadOnly(args.profile);
		}
		if (toolName === "subagent_parallel") {
			const tasks = args.tasks;
			if (!Array.isArray(tasks) || tasks.length === 0) return false;
			return tasks.every(
				(item) =>
					item &&
					typeof item === "object" &&
					isProfileReadOnly((item as Record<string, unknown>).profile),
			);
		}
		return options.isReadOnlyTool?.(toolName, args) === true;
	};

	const requiredPermissionFor = (toolName: string, args: Readonly<Record<string, unknown>>): string | undefined => {
		if (permissionMap[toolName]) return permissionMap[toolName];
		if (toolName.startsWith("mcp_")) {
			return isReadOnlyCall(toolName, args) ? "mcp:read" : "mcp:write";
		}
		return undefined;
	};

	const shouldGuardIdempotency = (toolName: string, args: Readonly<Record<string, unknown>>): boolean => {
		if (!idempotencyLedger) return false;
		if (isReadOnlyCall(toolName, args)) return false;
		if (isCustomIdempotencyTool(toolName) || extraCustomIdempotency.has(toolName)) return false;
		if (options.isUnsafeReplayTool?.(toolName) === true) return true;
		if (toolName.startsWith("mcp_")) return true;
		return false;
	};
	const taskScopedTools = new Set(options.taskScopedIdempotencyTools);
	const idempotencyCallId = (name: string, callId: string, taskId: string): string =>
		taskScopedTools.has(name) ? `task:${taskId}` : callId;

	const buildIdempotencyKey = (
		tenantId: string,
		conversationId: string,
		callId: string,
		toolName: string,
		args: Readonly<Record<string, unknown>>,
	): ToolIdempotencyKey => ({
		tenantId,
		conversationId,
		callId,
		toolName,
		argsHash: hashToolArgs(args),
	});

	// Claimed-key handshake between beforeTool and afterTool. beforeTool sees validated/coerced
	// arguments, while afterTool receives the original model-issued call — so recomputing the
	// args hash in afterTool can miss the claimed key entirely (e.g. an optional arg present as
	// explicit `null` originally but omitted after coercion). Stashing the ledger key claimed in
	// beforeTool lets afterTool commit (and serve replay hits) under that exact key. Conversation
	// ids are globally unique and tenant-bound (ConversationMetaDoc), so (conversationId, ledger call ID)
	// keys the map; the stored ledger key itself carries the tenantId, keeping the ledger
	// tenant-scoped. Entries are single-use (consumed by afterTool) and the map is bounded.
	interface IdempotencyHandshake {
		readonly ledgerKey: ToolIdempotencyKey;
		readonly committedResult?: ToolExecutionResult;
	}
	const IDEMPOTENCY_HANDSHAKE_MAX = 1000;
	const idempotencyHandshakes = new Map<string, IdempotencyHandshake>();
	const handshakeMapKey = (conversationId: string, callId: string): string => `${conversationId} ${callId}`;
	const stashHandshake = (entry: IdempotencyHandshake): void => {
		const mapKey = handshakeMapKey(entry.ledgerKey.conversationId, entry.ledgerKey.callId);
		idempotencyHandshakes.delete(mapKey);
		idempotencyHandshakes.set(mapKey, entry);
		while (idempotencyHandshakes.size > IDEMPOTENCY_HANDSHAKE_MAX) {
			const oldest = idempotencyHandshakes.keys().next().value;
			if (oldest === undefined) break;
			idempotencyHandshakes.delete(oldest);
		}
	};
	const consumeHandshake = (conversationId: string, callId: string): IdempotencyHandshake | undefined => {
		const mapKey = handshakeMapKey(conversationId, callId);
		const entry = idempotencyHandshakes.get(mapKey);
		if (entry !== undefined) idempotencyHandshakes.delete(mapKey);
		return entry;
	};

	return defineExtension({
		name: "guard-shaping",
		hooks: [
			hook(ToolTask, {
				beforeTool: async (call, api, context) => {
					const callArgs = (call.arguments ?? {}) as Record<string, unknown>;

					// 1. Defense-in-depth: block any attempt to inject tenant/user identity via args
					for (const key of Object.keys(callArgs)) {
						if (SPOOFED_TENANT_KEYS.has(key)) {
							return {
								block: `Security violation: argument "${key}" is forbidden; tenant scope is bound by runtime.`,
							};
						}
					}

					const meta = await api.snapshot(ConversationMetaDoc, api.conversationId, context);
					const tenant = meta ? deserializeTenantFromDoc(meta) : undefined;
					const tenantId = tenant?.tenantId ?? "default";
					const userId = tenant?.userId ?? "anonymous";

					const redactAuditText = (text: string): string =>
						redactSecrets(text, options.extraRedactionPatterns ? { extraPatterns: options.extraRedactionPatterns } : undefined).text;

					const recordAudit = (
						tier: "allow" | "ask" | "deny",
						decision: "allowed" | "blocked" | "approval_requested" | "approved" | "denied" | "expired",
						reason?: string,
						reviewer?: string,
					): void => {
						try {
							auditStore?.recordAudit({
								tenantId,
								userId,
								conversationId: String(api.conversationId),
								taskId: String(api.taskId),
								callId: call.id,
								toolName: call.name,
								tier,
								decision,
								// Reasons can carry approver notes or policy text: persist them redacted, like approval summaries.
								...(reason ? { reason: redactAuditText(reason) } : {}),
								...(reviewer ? { reviewer } : {}),
								createdAt: api.now(),
							});
						} catch {
							// Audit storage failure must never crash tool dispatch
						}
					};

					// 2. Read-only Plan Mode check (fail-closed: mutating tools deterministically blocked)
					const modeDoc = await api.snapshot(ConversationModeDoc, api.conversationId, context);
					if (modeDoc?.mode === "plan" && !isReadOnlyCall(call.name, callArgs)) {
						const reason = `Plan mode active: mutating tool "${call.name}" is blocked. Finalize your plan with plan_set/plan_view and wait for execution mode.`;
						recordAudit("deny", "blocked", reason);
						return { block: reason };
					}

					// 3. RBAC permission check
					const requiredPermission = requiredPermissionFor(call.name, callArgs);
					if (requiredPermission) {
						if (!tenant) {
							const reason = `Missing conversation tenant metadata for authorization check on "${call.name}"`;
							recordAudit("deny", "blocked", reason);
							return { block: reason };
						}
						if (!hasPermission(tenant, requiredPermission)) {
							const reason = `Authorization denied: missing permission "${requiredPermission}" for tool "${call.name}"`;
							recordAudit("deny", "blocked", reason);
							return { block: reason };
						}
					}

					// 4. Three-tier permission policy (`allow` | `ask` | `deny`)
					const policyDecision = evaluatePermissionPolicy(call.name, permissionPolicy);
					if (policyDecision.tier === "deny") {
						const reason = policyDecision.reason ?? `Tool "${call.name}" is denied by permission policy.`;
						recordAudit("deny", "blocked", reason);
						return { block: reason };
					}

					if (policyDecision.tier === "ask") {
						const signalKey = await api.memo("tool_gate.key", `gate_${call.id}`, context);
						const signalState = await api.readSignal(ToolGateApprovalSignal, signalKey, context);

						if (signalState !== undefined) {
							try {
								auditStore?.deletePendingGateApproval(String(api.taskId));
							} catch {
								// best effort cleanup
							}

							if (signalState.kind === "expired") {
								const reason = `Approval gate for tool "${call.name}" expired without a decision.`;
								recordAudit("ask", "expired", reason);
								return { block: reason };
							}

							const decision = signalState.value;
							const reviewer = decision.reviewer ?? "reviewer";
							const notePart = decision.note ? ` Note: ${decision.note}` : "";
							if (!decision.approved) {
								const reason = `Permission denied by ${reviewer} for tool "${call.name}".${notePart}`;
								recordAudit("ask", "denied", reason, reviewer);
								return { block: reason };
							}

							recordAudit("ask", "approved", `Approved by ${reviewer}.${notePart}`, reviewer);
							// Fall through to step 5 (idempotency guard) before allowing execution
						} else {
							// No decision yet: record pending gate approval and durably park before tool executes
							const createdAt = api.now();
							const summary = `${policyDecision.reason ?? `Approve execution of "${call.name}"`} args=${summarizeArgs(callArgs, options.extraRedactionPatterns)}`;
							try {
								auditStore?.upsertPendingGateApproval({
									taskId: String(api.taskId),
									tenantId,
									userId,
									conversationId: String(api.conversationId),
									callId: call.id,
									toolName: call.name,
									action: `tool_gate:${call.name}`,
									summary,
									signalName: ToolGateApprovalSignal.name,
									signalKey,
									createdAt,
								});
							} catch {
								// best effort
							}
							recordAudit("ask", "approval_requested", summary);

							return {
								sleep: {
									signals: [ToolGateApprovalSignal.key(signalKey)],
									until: createdAt + policyDecision.approvalTimeoutMs,
								},
							};
						}
					} else if (policyDecision.matchedRule) {
						recordAudit("allow", "allowed", policyDecision.reason);
					}

					// 5. Generic tool-execution idempotency guard for `replay: "unsafe"` and mutating MCP tools
					if (idempotencyLedger && shouldGuardIdempotency(call.name, callArgs)) {
						const callId = idempotencyCallId(call.name, call.id, String(api.taskId));
						const key = buildIdempotencyKey(tenantId, String(api.conversationId), callId, call.name, callArgs);
						const claim = idempotencyLedger.claim<ToolExecutionResult>(key, api.now());
						if (claim.kind === "claimed") {
							stashHandshake({ ledgerKey: key });
						}
						if (claim.kind === "committed") {
							// Stash the committed result so afterTool serves it directly instead of
							// re-looking it up — the ledger entry could expire between beforeTool and
							// afterTool, and the recomputed args hash may not match the claimed one.
							stashHandshake({ ledgerKey: key, committedResult: claim.result });
							return { block: `${IDEMPOTENT_REPLAY_SENTINEL}:${key.argsHash}` };
						}
						if (claim.kind === "in_flight") {
							const reason = `Idempotency guard: tool "${call.name}" (call "${call.id}") is already in_flight from a previous worker attempt; refusing duplicate execution to prevent double side effects. Inspect external state before retrying with a new call.`;
							recordAudit("deny", "blocked", reason);
							return { block: reason };
						}
					}

					return undefined;
				},

				afterTool: async (call, result, api, context) => {
					// Clean up any pending gate record if the task settled/aborted/errored
					try {
						auditStore?.deletePendingGateApproval(String(api.taskId));
					} catch {
						// best effort
					}

					const callArgs = (call.arguments ?? {}) as Record<string, unknown>;
					const callId = idempotencyCallId(call.name, call.id, String(api.taskId));
					// Consume the beforeTool handshake (single-use; cleaned up here). When present it
					// supersedes recomputation from these original arguments, whose hash may differ
					// from the coerced-args hash claimed in beforeTool. Absent (e.g. after a restart),
					// fall back to recomputing the key below.
					const handshake = idempotencyLedger
						? consumeHandshake(String(api.conversationId), callId)
						: undefined;
					const guardedForIdempotency =
						handshake !== undefined ||
						(idempotencyLedger !== undefined && shouldGuardIdempotency(call.name, callArgs));

					// 0. Short-circuit committed idempotent replay hit blocked in beforeTool with our internal sentinel
					const isReplayHitSentinel =
						idempotencyLedger !== undefined &&
						(result.diagnostics ?? []).some(
							(d) => d.code === "blocked" && typeof d.message === "string" && d.message.includes(IDEMPOTENT_REPLAY_SENTINEL),
						);
					if (isReplayHitSentinel && idempotencyLedger) {
						let cached: ToolExecutionResult | undefined = handshake?.committedResult;
						if (!cached) {
							const meta = await api.snapshot(ConversationMetaDoc, api.conversationId, context);
							const tenantId = meta?.tenant.tenantId ?? "default";
							const key =
								handshake?.ledgerKey ??
								buildIdempotencyKey(tenantId, String(api.conversationId), callId, call.name, callArgs);
							cached = idempotencyLedger.getCommitted<ToolExecutionResult>(key, api.now());
						}
						if (cached) {
							return {
								...cached,
								isError: cached.isError === true,
								diagnostics: [
									...(cached.diagnostics ?? []),
									{
										severity: "info",
										code: "idempotent_replay_hit",
										message: `Returned cached committed result for tool "${call.name}" (call "${call.id}") without re-executing side effects.`,
									},
								],
							};
						}
					}

					const commitIdempotencyIfEligible = async (finalResult: ToolExecutionResult): Promise<void> => {
						if (!guardedForIdempotency || !idempotencyLedger) return;
						const diagCodes = (result.diagnostics ?? [])
							.map((d) => d.code)
							.filter((code): code is string => typeof code === "string");
						// If the call never executed (blocked / invalid args / unavailable) or crashed mid-flight, do NOT commit.
						if (diagCodes.some((c) => NON_EXECUTED_DIAGNOSTICS.has(c) || CRASH_INTERRUPTED_DIAGNOSTICS.has(c))) {
							return;
						}
						try {
							let key = handshake?.ledgerKey;
							if (!key) {
								const meta = await api.snapshot(ConversationMetaDoc, api.conversationId, context);
								const tenantId = meta?.tenant.tenantId ?? "default";
								key = buildIdempotencyKey(tenantId, String(api.conversationId), callId, call.name, callArgs);
							}
							idempotencyLedger.commit(key, finalResult, api.now());
						} catch {
							// Best effort: ledger write failure must never discard an already-completed tool result
						}
					};

					if (!result.output || result.output.length === 0) {
						await commitIdempotencyIfEligible(result);
						return undefined;
					}

					const textBlocks = result.output.filter((b) => b.type === "text");
					if (textBlocks.length === 0) {
						await commitIdempotencyIfEligible(result);
						return undefined;
					}

					let fullText = contentText(textBlocks);
					let mutated = false;
					const extraDiagnostics: NonNullable<ToolExecutionResult["diagnostics"]>[number][] = [];
					const extraDetails: Record<string, unknown> = {};

					// 1. Secret & credential redaction (runs BEFORE artifact persistence AND for nested codemode calls)
					if (secretRedactionEnabled) {
						const redaction = redactSecrets(fullText, {
							...(options.extraRedactionPatterns ? { extraPatterns: options.extraRedactionPatterns } : {}),
						});
						if (redaction.redactedCount > 0) {
							fullText = redaction.text;
							mutated = true;
							extraDetails.secretsRedacted = redaction.redactedCount;
							extraDetails.secretCategories = [...redaction.categories];
							extraDiagnostics.push({
								severity: "warn",
								code: "secret_redacted",
								message: `Redacted ${redaction.redactedCount} sensitive value(s) (${redaction.categories.join(", ")}) from "${call.name}" output.`,
							});
						}
					}

					const nonTextBlocks = result.output.filter((b) => b.type !== "text");
					const existingDetails =
						result.details !== undefined &&
						result.details !== null &&
						typeof result.details === "object" &&
						!Array.isArray(result.details)
							? (result.details as Record<string, unknown>)
							: {};

					// Nested calls (codemode scripts) hand their value to the script, not the transcript,
					// so offloading their text would only litter the artifact store (secret redaction still applies!).
					if (call.parent) {
						if (!mutated) {
							await commitIdempotencyIfEligible(result);
							return undefined;
						}
						const nestedResult: ToolExecutionResult = {
							...result,
							output: [{ type: "text", text: fullText }, ...nonTextBlocks],
							details: { ...existingDetails, ...extraDetails } as ToolExecutionResult["details"],
							diagnostics: [...(result.diagnostics ?? []), ...extraDiagnostics],
						};
						await commitIdempotencyIfEligible(nestedResult);
						return nestedResult;
					}

					// 2. 6KB Tool output cap + artifact offload
					const totalBytes = Buffer.byteLength(fullText, "utf8");
					if (totalBytes <= maxBytes) {
						if (!mutated) {
							await commitIdempotencyIfEligible(result);
							return undefined;
						}
						const smallResult: ToolExecutionResult = {
							...result,
							output: [{ type: "text", text: fullText }, ...nonTextBlocks],
							details: { ...existingDetails, ...extraDetails } as ToolExecutionResult["details"],
							diagnostics: [...(result.diagnostics ?? []), ...extraDiagnostics],
						};
						await commitIdempotencyIfEligible(smallResult);
						return smallResult;
					}

					const meta = await api.snapshot(ConversationMetaDoc, api.conversationId, context);
					const tenantId = meta?.tenant.tenantId ?? "default";
					const userId = meta?.tenant.userId ?? "anonymous";

					let artifact: Awaited<ReturnType<typeof capabilities.artifacts.put>>;
					try {
						artifact = await capabilities.artifacts.put(tenantId, userId, fullText, {
							contentType: "text/plain; charset=utf-8",
							sourceTool: call.name,
							conversationId: String(api.conversationId),
						});
					} catch {
						// Artifact storage failed: `fullText` is already secret-redacted above, so commit and
						// return a bounded head/tail preview instead of discarding the completed tool result.
						// No artifact id exists — the diagnostic records the offload failure.
						const notice = [
							`\n\n[Output truncated: ${totalBytes} bytes exceeded ${maxBytes}-byte cap.]`,
							`Artifact offload failed; returning a bounded preview instead of the full output.`,
						].join("\n");
						const noticeBytes = Buffer.byteLength(notice, "utf8");
						const previewBudget = Math.max(512, maxBytes - noticeBytes - 64);
						const { head, tail } = truncateUtf8HeadTail(fullText, previewBudget);
						const fallbackText = `${head}\n\n... [truncated ${totalBytes} bytes total] ...\n\n${tail}${notice}`;
						const fallback: ToolExecutionResult = {
							...result,
							output: [{ type: "text", text: fallbackText }, ...nonTextBlocks],
							details: {
								...existingDetails,
								...extraDetails,
								artifactOffloadFailed: true,
								originalBytes: totalBytes,
								cappedBytes: maxBytes,
							} as ToolExecutionResult["details"],
							diagnostics: [
								...(result.diagnostics ?? []),
								...extraDiagnostics,
								{
									severity: "warn",
									code: "artifact_offload_failed",
									message: `Tool "${call.name}" output (${totalBytes} bytes) exceeded the ${maxBytes}-byte cap and could not be offloaded to an artifact; returning a bounded preview.`,
								},
							],
						};
						await commitIdempotencyIfEligible(fallback);
						return fallback;
					}

					const notice = [
						`\n\n[Output truncated: ${totalBytes} bytes exceeded ${maxBytes}-byte cap.]`,
						`Full output saved as artifact "${artifact.id}".`,
						`Use artifact_read({ "artifactId": "${artifact.id}", "offset": 0, "limit": 4000 }) to inspect further.`,
					].join("\n");

					const noticeBytes = Buffer.byteLength(notice, "utf8");
					const previewBudget = Math.max(512, maxBytes - noticeBytes - 64);
					const { head, tail } = truncateUtf8HeadTail(fullText, previewBudget);
					const shapedText = `${head}\n\n... [truncated ${totalBytes} bytes total] ...\n\n${tail}${notice}`;

					const shaped: ToolExecutionResult = {
						...result,
						output: [{ type: "text", text: shapedText }, ...nonTextBlocks],
						details: {
							...existingDetails,
							...extraDetails,
							offloadedArtifactId: artifact.id,
							originalBytes: totalBytes,
							cappedBytes: maxBytes,
						} as ToolExecutionResult["details"],
						diagnostics: [
							...(result.diagnostics ?? []),
							...extraDiagnostics,
							{
								severity: "info",
								code: "artifact_offloaded",
								message: `Tool "${call.name}" output (${totalBytes} bytes) offloaded to artifact "${artifact.id}".`,
							},
						],
					};

					await commitIdempotencyIfEligible(shaped);
					return shaped;
				},
			}),
		],
	});
}
