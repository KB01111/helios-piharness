import { createHash } from "node:crypto";
import type { ToolPackDefinition } from "../harness/registry.js";
import { createTenantScopedTool, defineToolPack } from "../tools/tool-pack.js";
import { EMBEDDED_LIMITS, type HostToolSpec } from "./protocol.js";

export const HOST_TOOL_PACK_NAME = "host";

export interface HostToolOutcome {
	readonly isError: boolean;
	readonly content: string;
}

/** How the harness reaches tools that only the embedding host may execute. */
export interface HostToolBridge {
	/** Resolves with the host's result, or rejects when the run is aborted or the host goes away. */
	call(callId: string, name: string, args: Readonly<Record<string, unknown>>, signal?: AbortSignal): Promise<HostToolOutcome>;
}

/**
 * Tool names the harness already owns. A host tool may not shadow or impersonate one. Exact names, not prefixes:
 * hosts legitimately name their own integration tools `mcp_<server>_<hash>`.
 */
export const RESERVED_TOOL_NAMES: ReadonlySet<string> = new Set([
	"advisor_consult",
	"artifact_read",
	"codemode",
	"domain_lookup_record",
	"domain_mutate_record",
	"domain_request_approval",
	"file_find",
	"file_index_map",
	"file_search",
	"file_symbol_def",
	"mcp_discover",
	"mcp_list_servers",
	"memory_forget",
	"memory_pin",
	"memory_search",
	"plan_set",
	"plan_update",
	"plan_view",
	"skill_read",
	"subagent_delegate",
	"subagent_parallel",
	"subagent_start",
	"subagent_status",
	"tool_search",
]);

export function assertHostToolNameAllowed(name: string): void {
	if (RESERVED_TOOL_NAMES.has(name)) {
		throw new Error(`Host tool "${name}" conflicts with a built-in harness tool name`);
	}
}

/**
 * Builds one tool per host tool spec. Executing a tool never runs anything in the sidecar: the call is forwarded
 * to the host, which applies its own approval, sandbox and audit pipeline and returns the text the model sees.
 *
 * Calls are sequential: the host serialises approvals per run, and the model's tool calls in one turn must not
 * interleave their prompts.
 */
export function createHostToolPack(specs: readonly HostToolSpec[], bridge: HostToolBridge): ToolPackDefinition {
	for (const spec of specs) assertHostToolNameAllowed(spec.name);
	// A provider may reuse a call id within one conversation after the first call settled; the counter
	// keeps the host idempotency key unique per invocation so a reused id cannot return a stale result.
	let invocationCounter = 0;
	const tools = specs.map((spec) =>
		createTenantScopedTool({
			name: spec.name,
			description: spec.description || `Host tool ${spec.name}.`,
			parameters: spec.parameters,
			// A host side effect must never be silently repeated by a replay: the host owns idempotency.
			replay: "unsafe",
			executionMode: "sequential",
			async execute(args, _tenant, api, context) {
				// Host ids are opaque and bounded even when the provider uses a long id.
				const callId = createHash("sha256")
					.update(JSON.stringify([String(api.conversationId), api.callId, ++invocationCounter]))
					.digest("hex");
				const outcome = await bridge.call(callId, spec.name, (args ?? {}) as Record<string, unknown>, context.abortSignal);
				const text =
					outcome.content.length > EMBEDDED_LIMITS.maxToolResultChars
						? `${outcome.content.slice(0, EMBEDDED_LIMITS.maxToolResultChars)}\n[truncated]`
						: outcome.content;
				return {
					...(outcome.isError ? { isError: true } : {}),
					output: [{ type: "text", text: text || (outcome.isError ? "The tool failed." : "Done.") }],
				};
			},
		}),
	);
	return defineToolPack({
		name: HOST_TOOL_PACK_NAME,
		description: "Tools executed by the application that embeds the harness (files, commands, integrations).",
		tools,
	});
}
