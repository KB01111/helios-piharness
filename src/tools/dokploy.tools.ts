import type { ToolExecutionResult } from "@earendil-works/pi-durable";
import { bool, int, obj, oneOf, opt, str } from "@earendil-works/pi-schema";
import type { ToolPackDefinition } from "../harness/registry.js";
import { readBoundedText } from "../mcp/mcp-client.js";
import { createTenantScopedTool, defineToolPack } from "./tool-pack.js";

/**
 * Zero-dependency Dokploy HTTP API ToolPack built on Node 22's `fetch`.
 *
 * Security invariants:
 * - `apiKey` stays inside the client closure (`x-api-key` header) and is never surfaced in outputs/errors.
 * - `baseUrl` is strictly validated to `http:` or `https:`.
 * - `redirect: "error"` prevents credential leakage across redirects.
 * - Response bodies are read with bounded byte limits (`readBoundedText`).
 * - `dokploy_update_env` never echoes secret env contents back in its confirmation output.
 */

export interface DokployToolPackOptions {
	/** Dokploy API base URL (e.g. `"https://dokploy.example.com/api"`). */
	readonly baseUrl: string;
	/** Dokploy API key sent via `x-api-key`. Never logged or exposed. */
	readonly apiKey: string;
	/** Per-request timeout in milliseconds (default 30_000). */
	readonly timeoutMs?: number;
	/** Max response bytes read per HTTP request (default 2MB). */
	readonly maxResponseBytes?: number;
	/** Injectable `fetch` implementation for tests. */
	readonly fetchImpl?: typeof fetch;
}

export const DOKPLOY_READ_ONLY_TOOLS = [
	"dokploy_list_projects",
	"dokploy_get_application",
	"dokploy_get_compose",
	"dokploy_list_deployments",
	"dokploy_read_logs",
	"dokploy_read_traefik_config",
	"dokploy_server_status",
] as const;

export const DOKPLOY_TOOL_PERMISSIONS: Readonly<Record<string, string>> = {
	dokploy_list_projects: "dokploy:read",
	dokploy_get_application: "dokploy:read",
	dokploy_get_compose: "dokploy:read",
	dokploy_list_deployments: "dokploy:read",
	dokploy_read_logs: "dokploy:read",
	dokploy_read_traefik_config: "dokploy:read",
	dokploy_server_status: "dokploy:read",
	dokploy_redeploy: "dokploy:write",
	dokploy_reload_application: "dokploy:write",
	dokploy_update_env: "dokploy:write",
	dokploy_control_service: "dokploy:write",
};

const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_MAX_RESPONSE_BYTES = 2 * 1024 * 1024;

function validateDokployBaseUrl(raw: string): string {
	let parsed: URL;
	try {
		parsed = new URL(raw);
	} catch {
		throw new Error(`Invalid Dokploy base URL "${raw}"`);
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
		throw new Error(`Unsupported Dokploy URL protocol "${parsed.protocol}"; expected http: or https:`);
	}
	return parsed.toString().replace(/\/+$/, "");
}

interface DokployClient {
	get(path: string, query?: Readonly<Record<string, string | number | undefined>>, signal?: AbortSignal): Promise<unknown>;
	post(path: string, body: Record<string, unknown>, signal?: AbortSignal): Promise<unknown>;
}

function createDokployClient(options: DokployToolPackOptions): DokployClient {
	const baseUrl = validateDokployBaseUrl(options.baseUrl);
	const apiKey = options.apiKey.trim();
	if (!apiKey) {
		throw new Error("DokployToolPackOptions.apiKey must be a non-empty string");
	}
	const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
	const maxResponseBytes = options.maxResponseBytes ?? DEFAULT_MAX_RESPONSE_BYTES;
	const fetchImpl = options.fetchImpl ?? fetch;

	const send = async (
		method: "GET" | "POST",
		path: string,
		query?: Readonly<Record<string, string | number | undefined>>,
		body?: Record<string, unknown>,
		signal?: AbortSignal,
	): Promise<unknown> => {
		const controller = new AbortController();
		const timer = setTimeout(() => controller.abort(new Error(`Dokploy API request timed out after ${timeoutMs}ms`)), timeoutMs);
		timer.unref?.();

		const onAbort = () => controller.abort(signal?.reason);
		if (signal) {
			if (signal.aborted) {
				clearTimeout(timer);
				throw signal.reason instanceof Error ? signal.reason : new Error("Dokploy API request aborted");
			}
			signal.addEventListener("abort", onAbort, { once: true });
		}

		try {
			const cleanPath = path.startsWith("/") ? path : `/${path}`;
			const params = new URLSearchParams();
			if (query) {
				for (const [k, v] of Object.entries(query)) {
					if (v !== undefined && String(v).length > 0) {
						params.set(k, String(v));
					}
				}
			}
			const qs = params.toString();
			const url = `${baseUrl}${cleanPath}${qs ? `?${qs}` : ""}`;

			const res = await fetchImpl(url, {
				method,
				headers: {
					"x-api-key": apiKey,
					accept: "application/json, text/plain",
					...(body !== undefined ? { "content-type": "application/json" } : {}),
				},
				...(body !== undefined ? { body: JSON.stringify(body) } : {}),
				signal: controller.signal,
				redirect: "error",
			});

			const rawText = await readBoundedText(res, maxResponseBytes);
			if (!res.ok) {
				let detail = res.statusText || "request failed";
				if (rawText.trim()) {
					try {
						const parsed = JSON.parse(rawText) as { message?: unknown };
						if (typeof parsed.message === "string" && parsed.message.trim()) {
							detail = parsed.message.trim().slice(0, 240);
						} else {
							detail = rawText.trim().slice(0, 240);
						}
					} catch {
						detail = rawText.trim().slice(0, 240);
					}
				}
				throw new Error(`Dokploy API HTTP ${res.status}: ${detail}`);
			}

			if (!rawText.trim()) return null;
			const contentType = (res.headers.get("content-type") ?? "").toLowerCase();
			if (contentType.includes("application/json")) {
				try {
					return JSON.parse(rawText);
				} catch {
					return rawText;
				}
			}
			try {
				return JSON.parse(rawText);
			} catch {
				return rawText;
			}
		} finally {
			clearTimeout(timer);
			signal?.removeEventListener("abort", onAbort);
		}
	};

	return {
		get: (path, query, signal) => send("GET", path, query, undefined, signal),
		post: (path, body, signal) => send("POST", path, undefined, body, signal),
	};
}

function formatPayload(value: unknown): string {
	if (typeof value === "string") return value;
	if (value === null || value === undefined) return "(empty response)";
	return JSON.stringify(value, null, 2);
}

function errorText(prefix: string, error: unknown): string {
	return `${prefix}: ${error instanceof Error ? error.message : String(error)}`;
}

// ── Schemas ───────────────────────────────────────────────────────────────────────────────────────────────

const ListProjectsParams = obj({});

const GetApplicationParams = obj({
	applicationId: str({ description: "Dokploy application ID." }),
});

const GetComposeParams = obj({
	composeId: str({ description: "Dokploy compose stack ID." }),
});

const ListDeploymentsParams = obj({
	targetType: oneOf(["application", "compose"], { description: "Whether targetId refers to an application or compose stack." }),
	targetId: str({ description: "Application ID or Compose ID." }),
});

const ReadLogsParams = obj({
	targetType: oneOf(["application", "compose", "deployment"], { description: "Log source type." }),
	targetId: str({ description: "Application ID, Compose ID, or Deployment ID." }),
	containerId: opt(str({ description: "Container ID (required when targetType is compose)." })),
	tail: opt(int({ minimum: 1, maximum: 1000, description: "Max log lines to return (1-1000)." })),
	search: opt(str({ description: "Optional substring filter for application/compose logs." })),
});

const ReadTraefikConfigParams = obj({
	applicationId: str({ description: "Dokploy application ID." }),
});

const ServerStatusParams = obj({
	serverId: opt(str({ description: "Optional Dokploy server ID to inspect and validate; omit to list all servers." })),
});

const RedeployParams = obj({
	targetType: oneOf(["application", "compose"], { description: "Target service type to redeploy." }),
	targetId: str({ description: "Application ID or Compose ID." }),
	title: opt(str({ description: "Optional deployment title." })),
	description: opt(str({ description: "Optional deployment description/reason." })),
});

const ReloadApplicationParams = obj({
	applicationId: str({ description: "Dokploy application ID." }),
	appName: str({ description: "Dokploy internal appName for the application." }),
});

const UpdateEnvParams = obj({
	targetType: oneOf(["application", "compose"], { description: "Target service type whose environment is updated." }),
	targetId: str({ description: "Application ID or Compose ID." }),
	env: str({ description: "Full KEY=VALUE newline-delimited environment block." }),
	createEnvFile: opt(bool({ description: "Whether Dokploy should materialize a .env file (default true)." })),
});

const ControlServiceParams = obj({
	targetType: oneOf(["application", "compose"], { description: "Target service type to start or stop." }),
	targetId: str({ description: "Application ID or Compose ID." }),
	action: oneOf(["start", "stop"], { description: "Lifecycle action to perform." }),
});

// ── ToolPack ──────────────────────────────────────────────────────────────────────────────────────────────

export function createDokployToolPack(options: DokployToolPackOptions): ToolPackDefinition {
	const client = createDokployClient(options);

	const listProjectsTool = createTenantScopedTool({
		name: "dokploy_list_projects",
		description: "List all Dokploy projects, environments, and attached services. Replay-safe.",
		parameters: ListProjectsParams,
		replay: "safe",
		execute: async (_args, _tenant, _api, context) => {
			try {
				const data = await client.get("/project.all", undefined, context.abortSignal);
				const count = Array.isArray(data) ? data.length : 0;
				return {
					output: [{ type: "text", text: formatPayload(data) }],
					details: { projectCount: count },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("dokploy_list_projects failed", error) }] };
			}
		},
	});

	const getApplicationTool = createTenantScopedTool({
		name: "dokploy_get_application",
		description: "Fetch detailed configuration and status for a Dokploy application. Replay-safe.",
		parameters: GetApplicationParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context) => {
			try {
				const data = await client.get("/application.one", { applicationId: args.applicationId }, context.abortSignal);
				return {
					output: [{ type: "text", text: formatPayload(data) }],
					details: { applicationId: args.applicationId },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("dokploy_get_application failed", error) }] };
			}
		},
	});

	const getComposeTool = createTenantScopedTool({
		name: "dokploy_get_compose",
		description: "Fetch detailed configuration and status for a Dokploy Docker Compose stack. Replay-safe.",
		parameters: GetComposeParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context) => {
			try {
				const data = await client.get("/compose.one", { composeId: args.composeId }, context.abortSignal);
				return {
					output: [{ type: "text", text: formatPayload(data) }],
					details: { composeId: args.composeId },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("dokploy_get_compose failed", error) }] };
			}
		},
	});

	const listDeploymentsTool = createTenantScopedTool({
		name: "dokploy_list_deployments",
		description: "List deployment history for a Dokploy application or compose stack. Replay-safe.",
		parameters: ListDeploymentsParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context) => {
			try {
				const data =
					args.targetType === "application"
						? await client.get("/deployment.all", { applicationId: args.targetId }, context.abortSignal)
						: await client.get("/deployment.allByCompose", { composeId: args.targetId }, context.abortSignal);
				const count = Array.isArray(data) ? data.length : 0;
				return {
					output: [{ type: "text", text: formatPayload(data) }],
					details: { targetType: args.targetType, targetId: args.targetId, count },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("dokploy_list_deployments failed", error) }] };
			}
		},
	});

	const readLogsTool = createTenantScopedTool({
		name: "dokploy_read_logs",
		description: "Read runtime or build/deployment logs from Dokploy for an application, compose container, or deployment. Replay-safe.",
		parameters: ReadLogsParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context) => {
			if (args.targetType === "compose" && (!args.containerId || args.containerId.trim() === "")) {
				return {
					isError: true,
					output: [{ type: "text", text: 'dokploy_read_logs requires "containerId" when targetType is "compose".' }],
				};
			}

			try {
				let data: unknown;
				if (args.targetType === "application") {
					data = await client.get(
						"/application.readLogs",
						{
							applicationId: args.targetId,
							...(args.tail !== undefined ? { tail: args.tail } : {}),
							...(args.search ? { search: args.search } : {}),
						},
						context.abortSignal,
					);
				} else if (args.targetType === "compose") {
					data = await client.get(
						"/compose.readLogs",
						{
							composeId: args.targetId,
							containerId: args.containerId!.trim(),
							...(args.tail !== undefined ? { tail: args.tail } : {}),
							...(args.search ? { search: args.search } : {}),
						},
						context.abortSignal,
					);
				} else {
					data = await client.get(
						"/deployment.readLogs",
						{
							deploymentId: args.targetId,
							...(args.tail !== undefined ? { tail: args.tail } : {}),
						},
						context.abortSignal,
					);
				}

				return {
					output: [{ type: "text", text: formatPayload(data) }],
					details: { targetType: args.targetType, targetId: args.targetId },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("dokploy_read_logs failed", error) }] };
			}
		},
	});

	const readTraefikConfigTool = createTenantScopedTool({
		name: "dokploy_read_traefik_config",
		description: "Read the generated Traefik routing/TLS configuration for a Dokploy application. Replay-safe.",
		parameters: ReadTraefikConfigParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context) => {
			try {
				const data = await client.get(
					"/application.readTraefikConfig",
					{ applicationId: args.applicationId },
					context.abortSignal,
				);
				return {
					output: [{ type: "text", text: formatPayload(data) }],
					details: { applicationId: args.applicationId },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("dokploy_read_traefik_config failed", error) }] };
			}
		},
	});

	const serverStatusTool = createTenantScopedTool({
		name: "dokploy_server_status",
		description: "List all Dokploy servers, or inspect and validate connectivity for a specific serverId. Replay-safe.",
		parameters: ServerStatusParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context): Promise<ToolExecutionResult> => {
			try {
				if (args.serverId?.trim()) {
					const serverId = args.serverId.trim();
					const [server, validation] = await Promise.all([
						client.get("/server.one", { serverId }, context.abortSignal),
						client.get("/server.validate", { serverId }, context.abortSignal),
					]);
					return {
						output: [{ type: "text", text: formatPayload({ server, validation }) }],
						details: { serverId },
					};
				}
				const servers = await client.get("/server.all", undefined, context.abortSignal);
				return {
					output: [{ type: "text", text: formatPayload(servers) }],
					details: { serverCount: Array.isArray(servers) ? servers.length : 0 },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("dokploy_server_status failed", error) }] };
			}
		},
	});

	const redeployTool = createTenantScopedTool({
		name: "dokploy_redeploy",
		description: "Trigger a Dokploy redeploy for an application or compose stack. Mutating / non-replayable.",
		parameters: RedeployParams,
		replay: "unsafe",
		callers: ["model"],
		execute: async (args, _tenant, _api, context) => {
			try {
				const path = args.targetType === "application" ? "/application.redeploy" : "/compose.redeploy";
				const idKey = args.targetType === "application" ? "applicationId" : "composeId";
				const body: Record<string, unknown> = {
					[idKey]: args.targetId,
					...(args.title ? { title: args.title } : {}),
					...(args.description ? { description: args.description } : {}),
				};
				const res = await client.post(path, body, context.abortSignal);
				return {
					output: [
						{
							type: "text",
							text: `Triggered Dokploy redeploy for ${args.targetType} "${args.targetId}".${res ? `\n${formatPayload(res)}` : ""}`,
						},
					],
					details: { targetType: args.targetType, targetId: args.targetId },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("dokploy_redeploy failed", error) }] };
			}
		},
	});

	const reloadApplicationTool = createTenantScopedTool({
		name: "dokploy_reload_application",
		description: "Reload a running Dokploy application without a full rebuild. Mutating / non-replayable.",
		parameters: ReloadApplicationParams,
		replay: "unsafe",
		callers: ["model"],
		execute: async (args, _tenant, _api, context) => {
			try {
				const res = await client.post(
					"/application.reload",
					{ applicationId: args.applicationId, appName: args.appName },
					context.abortSignal,
				);
				return {
					output: [
						{
							type: "text",
							text: `Reloaded Dokploy application "${args.appName}" (${args.applicationId}).${res ? `\n${formatPayload(res)}` : ""}`,
						},
					],
					details: { applicationId: args.applicationId, appName: args.appName },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("dokploy_reload_application failed", error) }] };
			}
		},
	});

	const updateEnvTool = createTenantScopedTool({
		name: "dokploy_update_env",
		description:
			"Save environment variables for a Dokploy application or compose stack. Secret values are not echoed back. Mutating / non-replayable.",
		parameters: UpdateEnvParams,
		replay: "unsafe",
		callers: ["model"],
		execute: async (args, _tenant, _api, context) => {
			const createEnvFile = args.createEnvFile ?? true;
			const nonEmptyLines = args.env
				.split(/\r?\n/)
				.map((l) => l.trim())
				.filter((l) => l.length > 0 && !l.startsWith("#")).length;
			try {
				if (args.targetType === "application") {
					await client.post(
						"/application.saveEnvironment",
						{
							applicationId: args.targetId,
							env: args.env,
							buildArgs: "",
							buildSecrets: "",
							createEnvFile,
						},
						context.abortSignal,
					);
				} else {
					await client.post(
						"/compose.saveEnvironment",
						{
							composeId: args.targetId,
							env: args.env,
							createEnvFile,
						},
						context.abortSignal,
					);
				}
				return {
					output: [
						{
							type: "text",
							text: `Saved environment configuration for Dokploy ${args.targetType} "${args.targetId}" (${nonEmptyLines} variable line(s), createEnvFile=${createEnvFile}).`,
						},
					],
					details: {
						targetType: args.targetType,
						targetId: args.targetId,
						variableLines: nonEmptyLines,
						createEnvFile,
					},
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("dokploy_update_env failed", error) }] };
			}
		},
	});

	const controlServiceTool = createTenantScopedTool({
		name: "dokploy_control_service",
		description: "Start or stop a Dokploy application or compose stack. Mutating / non-replayable.",
		parameters: ControlServiceParams,
		replay: "unsafe",
		callers: ["model"],
		execute: async (args, _tenant, _api, context) => {
			try {
				const path =
					args.targetType === "application"
						? `/application.${args.action}`
						: `/compose.${args.action}`;
				const idKey = args.targetType === "application" ? "applicationId" : "composeId";
				const res = await client.post(path, { [idKey]: args.targetId }, context.abortSignal);
				return {
					output: [
						{
							type: "text",
							text: `Requested "${args.action}" on Dokploy ${args.targetType} "${args.targetId}".${res ? `\n${formatPayload(res)}` : ""}`,
						},
					],
					details: { targetType: args.targetType, targetId: args.targetId, action: args.action },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("dokploy_control_service failed", error) }] };
			}
		},
	});

	return defineToolPack({
		name: "dokploy",
		description: "Dokploy project, deployment, log, Traefik, server inspection, and lifecycle management tools.",
		tools: [
			listProjectsTool,
			getApplicationTool,
			getComposeTool,
			listDeploymentsTool,
			readLogsTool,
			readTraefikConfigTool,
			serverStatusTool,
			redeployTool,
			reloadApplicationTool,
			updateEnvTool,
			controlServiceTool,
		],
	});
}
