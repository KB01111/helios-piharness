import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { matchesToolPattern } from "../security/permission-policy.js";

/**
 * Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 client & lazy server registry.
 *
 * Inspired by `pi-mcp-adapter` and `antiproton`:
 * - Lazy server startup & metadata caching (no startup blocking, minimal prompt overhead).
 * - Credentials (`headers`, `env`) stay inside the transport and are NEVER surfaced to the model
 *   or returned by status/list endpoints.
 * - Pluggable `McpTransport` supports Streamable HTTP (JSON + SSE) and Stdio child processes
 *   out of the box as well as custom in-process / test transports.
 */

export interface McpJsonRpcRequest {
	readonly jsonrpc: "2.0";
	readonly id: number | string;
	readonly method: string;
	readonly params?: Record<string, unknown>;
}

export interface McpJsonRpcResponse {
	readonly jsonrpc: "2.0";
	readonly id: number | string | null;
	readonly result?: unknown;
	readonly error?: {
		readonly code: number;
		readonly message: string;
		readonly data?: unknown;
	};
}

export interface McpTransport {
	send(request: McpJsonRpcRequest, signal?: AbortSignal): Promise<McpJsonRpcResponse>;
	close?(): Promise<void> | void;
	/** Optional liveness probe: `false` means a respawned transport needs a fresh `initialize`. */
	alive?(): boolean;
}

export interface McpToolAnnotations {
	readonly readOnlyHint?: boolean;
	readonly destructiveHint?: boolean;
	readonly idempotentHint?: boolean;
	readonly openWorldHint?: boolean;
}

export interface McpToolDescriptor {
	readonly name: string;
	readonly description: string;
	readonly inputSchema: Record<string, unknown>;
	readonly annotations?: McpToolAnnotations;
}

export interface McpContentItem {
	readonly type: string;
	readonly text?: string;
	readonly data?: string;
	readonly mimeType?: string;
}

export interface McpToolCallResult {
	readonly content: readonly McpContentItem[];
	readonly isError?: boolean;
	readonly structuredContent?: unknown;
}

export interface McpServerConfig {
	/** Stable identifier used to namespace tools as `mcp_<name>__<tool>`. */
	readonly name: string;
	/** Streamable HTTP / JSON-RPC endpoint URL (required unless `command` or custom `transport` is supplied). */
	readonly url?: string;
	/** Optional custom headers for HTTP transport (e.g. Authorization). Never logged or exposed to the LLM. */
	readonly headers?: Readonly<Record<string, string>>;
	/** Stdio executable command to spawn (alternative to `url` or `transport`). */
	readonly command?: string;
	/** Arguments passed to the stdio `command`. */
	readonly args?: readonly string[];
	/** Extra environment variables for the stdio child process. Never logged or exposed by `listServers()`. */
	readonly env?: Readonly<Record<string, string>>;
	/** Optional working directory for the stdio child process. */
	readonly cwd?: string;
	/** Custom transport (stdio wrapper, in-process server, or test double). */
	readonly transport?: McpTransport;
	/** Per-request timeout in milliseconds (default 30_000). */
	readonly timeoutMs?: number;
	/** Tool metadata cache TTL in milliseconds (default 300_000). */
	readonly cacheTtlMs?: number;
	/** Mark all tools from this server as read-only when server omits `annotations.readOnlyHint`. */
	readonly readOnly?: boolean;
	/** Glob patterns matching raw MCP tool names (e.g. `"*-one"`, `"*-all*"`, `"*-readLogs"`) treated as read-only. */
	readonly readOnlyTools?: readonly string[];
	/** Human description shown in `mcp_list_servers`. */
	readonly description?: string;
}

export interface McpServerSummary {
	readonly name: string;
	readonly description?: string;
	readonly connected: boolean;
	readonly discoveredTools: number;
	readonly readOnly: boolean;
	readonly lastDiscoveredAt?: number;
	readonly lastError?: string;
}

const DEFAULT_TIMEOUT_MS = 30_000;
/** Largest response body accepted from an MCP server (a hostile or broken server must not exhaust memory). */
export const DEFAULT_MAX_RESPONSE_BYTES = 4 * 1024 * 1024;
const MAX_LAST_ERROR_CHARS = 300;
const DEFAULT_CACHE_TTL_MS = 5 * 60_000;
const SAFE_SERVER_NAME = /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$/;
const SAFE_TOOL_NAME = /^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}$/;

export function formatMcpToolName(serverName: string, toolName: string): string {
	const cleanServer = serverName.replace(/[^a-zA-Z0-9_-]+/g, "_");
	const cleanTool = toolName.replace(/[^a-zA-Z0-9_-]+/g, "_");
	return `mcp_${cleanServer}__${cleanTool}`;
}

export function validateMcpServerUrl(raw: string): string {
	let parsed: URL;
	try {
		parsed = new URL(raw);
	} catch {
		throw new Error(`Invalid MCP server URL "${raw}"`);
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
		throw new Error(`Unsupported MCP server protocol "${parsed.protocol}"; expected http: or https:`);
	}
	return parsed.toString();
}

/** Parses SSE `data:` frames when a Streamable HTTP MCP server replies with `text/event-stream`. */
function parseSseJsonRpc(bodyText: string, expectedId: number | string): McpJsonRpcResponse {
	const lines = bodyText.split(/\r?\n/);
	let fallback: McpJsonRpcResponse | undefined;
	for (const line of lines) {
		if (!line.startsWith("data:")) continue;
		const payload = line.slice(5).trim();
		if (!payload || payload === "[DONE]") continue;
		try {
			const parsed = JSON.parse(payload) as McpJsonRpcResponse;
			if (parsed && parsed.jsonrpc === "2.0") {
				if (parsed.id === expectedId) return parsed;
				fallback = parsed;
			}
		} catch {
			// Skip non-JSON SSE comments/heartbeats
		}
	}
	if (fallback) return fallback;
	throw new Error("MCP Streamable HTTP SSE response contained no JSON-RPC payload");
}

/** Reads a response body as text, failing as soon as it exceeds `maxBytes` instead of buffering it all. */
export async function readBoundedText(res: Response, maxBytes: number): Promise<string> {
	const declared = Number.parseInt(res.headers.get("content-length") ?? "", 10);
	if (Number.isFinite(declared) && declared > maxBytes) {
		await res.body?.cancel().catch(() => undefined);
		throw new Error(`MCP response too large (${declared} bytes, limit ${maxBytes})`);
	}
	const body = res.body;
	if (!body) return "";
	const reader = body.getReader();
	const chunks: Uint8Array[] = [];
	let total = 0;
	try {
		for (;;) {
			const { done, value } = await reader.read();
			if (done) break;
			total += value.byteLength;
			if (total > maxBytes) {
				await reader.cancel().catch(() => undefined);
				throw new Error(`MCP response too large (over ${maxBytes} bytes)`);
			}
			chunks.push(value);
		}
	} finally {
		reader.releaseLock();
	}
	return Buffer.concat(chunks).toString("utf8");
}

/**
 * Standard MCP Streamable HTTP JSON-RPC 2.0 transport over Node's built-in `fetch`.
 */
export class HttpMcpTransport implements McpTransport {
	private readonly url: string;
	private readonly headers: Readonly<Record<string, string>>;
	private readonly timeoutMs: number;
	private readonly maxResponseBytes: number;
	private sessionId: string | undefined;

	constructor(options: {
		readonly url: string;
		readonly headers?: Readonly<Record<string, string>>;
		readonly timeoutMs?: number;
		readonly maxResponseBytes?: number;
	}) {
		this.url = validateMcpServerUrl(options.url);
		this.headers = options.headers ? { ...options.headers } : {};
		this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
		this.maxResponseBytes = options.maxResponseBytes ?? DEFAULT_MAX_RESPONSE_BYTES;
	}

	async send(request: McpJsonRpcRequest, signal?: AbortSignal): Promise<McpJsonRpcResponse> {
		const controller = new AbortController();
		const timer = setTimeout(() => controller.abort(new Error(`MCP request timed out after ${this.timeoutMs}ms`)), this.timeoutMs);
		timer.unref?.();

		const onAbort = () => controller.abort(signal?.reason);
		if (signal) {
			if (signal.aborted) {
				clearTimeout(timer);
				throw signal.reason instanceof Error ? signal.reason : new Error("MCP request aborted");
			}
			signal.addEventListener("abort", onAbort, { once: true });
		}

		try {
			const res = await fetch(this.url, {
				method: "POST",
				headers: {
					"content-type": "application/json",
					accept: "application/json, text/event-stream",
					...(this.sessionId ? { "mcp-session-id": this.sessionId } : {}),
					...this.headers,
				},
				body: JSON.stringify(request),
				signal: controller.signal,
				// A redirect could bounce credentialed requests to an internal address; an MCP endpoint must answer directly.
				redirect: "error",
			});

			const nextSession = res.headers.get("mcp-session-id");
			if (nextSession) this.sessionId = nextSession;

			if (!res.ok) {
				throw new Error(`MCP HTTP ${res.status}: ${res.statusText || "request failed"}`);
			}

			const contentType = (res.headers.get("content-type") ?? "").toLowerCase();
			const bodyText = await readBoundedText(res, this.maxResponseBytes);
			if (contentType.includes("text/event-stream")) {
				return parseSseJsonRpc(bodyText, request.id);
			}
			return JSON.parse(bodyText) as McpJsonRpcResponse;
		} finally {
			clearTimeout(timer);
			signal?.removeEventListener("abort", onAbort);
		}
	}
}

export interface StdioMcpTransportOptions {
	readonly command: string;
	readonly args?: readonly string[];
	readonly env?: Readonly<Record<string, string>>;
	readonly cwd?: string;
	readonly timeoutMs?: number;
	readonly maxResponseBytes?: number;
}

interface PendingStdioRequest {
	readonly resolve: (response: McpJsonRpcResponse) => void;
	readonly reject: (error: Error) => void;
	readonly timer: ReturnType<typeof setTimeout>;
	readonly cleanupAbort?: () => void;
}

/**
 * MCP Stdio JSON-RPC 2.0 transport over newline-delimited stdin/stdout of a lazily spawned child process.
 * Environment variables passed in `env` stay internal to the child process and are never exposed or logged.
 */
export class StdioMcpTransport implements McpTransport {
	private readonly command: string;
	private readonly args: readonly string[];
	private readonly env: Readonly<Record<string, string>> | undefined;
	private readonly cwd: string | undefined;
	private readonly timeoutMs: number;
	private readonly maxResponseBytes: number;
	private child: ChildProcessWithoutNullStreams | undefined;
	private closed = false;
	private stdoutChunks: Buffer[] = [];
	private stdoutBufferedBytes = 0;
	private readonly pending = new Map<string, PendingStdioRequest>();

	constructor(options: StdioMcpTransportOptions) {
		const trimmed = options.command.trim();
		if (!trimmed) {
			throw new Error("StdioMcpTransport requires a non-empty command");
		}
		this.command = trimmed;
		this.args = options.args ? [...options.args] : [];
		this.env = options.env ? { ...options.env } : undefined;
		this.cwd = options.cwd;
		this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
		this.maxResponseBytes = options.maxResponseBytes ?? DEFAULT_MAX_RESPONSE_BYTES;
	}

	async send(request: McpJsonRpcRequest, signal?: AbortSignal): Promise<McpJsonRpcResponse> {
		if (this.closed) {
			throw new Error("MCP stdio transport is closed");
		}
		if (signal?.aborted) {
			throw signal.reason instanceof Error ? signal.reason : new Error("MCP stdio request aborted");
		}

		const child = this.ensureProcess();
		const idKey = String(request.id);
		if (this.pending.has(idKey)) {
			throw new Error(`Duplicate pending MCP stdio JSON-RPC id "${idKey}"`);
		}

		return new Promise<McpJsonRpcResponse>((resolve, reject) => {
			const cleanup = (): void => {
				const entry = this.pending.get(idKey);
				if (!entry) return;
				clearTimeout(entry.timer);
				entry.cleanupAbort?.();
				this.pending.delete(idKey);
			};

			const timer = setTimeout(() => {
				cleanup();
				reject(new Error(`MCP stdio request timed out after ${this.timeoutMs}ms`));
			}, this.timeoutMs);
			timer.unref?.();

			let cleanupAbort: (() => void) | undefined;
			if (signal) {
				const onAbort = () => {
					cleanup();
					reject(signal.reason instanceof Error ? signal.reason : new Error("MCP stdio request aborted"));
				};
				signal.addEventListener("abort", onAbort, { once: true });
				cleanupAbort = () => signal.removeEventListener("abort", onAbort);
			}

			this.pending.set(idKey, {
				resolve: (response) => {
					cleanup();
					resolve(response);
				},
				reject: (error) => {
					cleanup();
					reject(error);
				},
				timer,
				cleanupAbort,
			});

			const payload = `${JSON.stringify(request)}\n`;
			child.stdin.write(payload, "utf8", (err) => {
				if (err) {
					const entry = this.pending.get(idKey);
					entry?.reject(new Error(`MCP stdio write failed: ${err.message}`));
				}
			});
		});
	}

	async close(): Promise<void> {
		this.closed = true;
		this.rejectAllPending(new Error("MCP stdio transport closed"));
		const proc = this.child;
		this.child = undefined;
		this.stdoutChunks = [];
		this.stdoutBufferedBytes = 0;
		if (!proc) return;

		await new Promise<void>((resolve) => {
			let settled = false;
			let forceTimer: NodeJS.Timeout | undefined;
			const finish = () => {
				if (settled) return;
				settled = true;
				if (forceTimer) clearTimeout(forceTimer);
				resolve();
			};

			if (proc.exitCode !== null || proc.killed) {
				finish();
				return;
			}

			proc.once("exit", finish);
			proc.once("close", finish);
			proc.once("error", finish);

			try {
				proc.stdin.end();
			} catch {
				// ignore stdin close errors
			}
			try {
				proc.kill();
			} catch {
				// ignore kill errors
			}

			forceTimer = setTimeout(() => {
				try {
					proc.kill("SIGKILL");
				} catch {
					// ignore
				}
				finish();
			}, 1500);
			forceTimer.unref?.();
		});
	}

	alive(): boolean {
		return this.child !== undefined && this.child.exitCode === null && !this.child.killed;
	}

	private ensureProcess(): ChildProcessWithoutNullStreams {
		if (this.child && this.child.exitCode === null && !this.child.killed) {
			return this.child;
		}
		this.stdoutChunks = [];
		this.stdoutBufferedBytes = 0;

		const proc = spawn(this.command, [...this.args], {
			...(this.cwd ? { cwd: this.cwd } : {}),
			env: this.env ? { ...process.env, ...this.env } : process.env,
			stdio: ["pipe", "pipe", "pipe"],
			windowsHide: true,
		});

		this.child = proc;

		proc.stdout.on("data", (chunk: Buffer) => {
			if (this.child !== proc) return;
			this.handleStdoutChunk(chunk);
		});

		proc.stdin.on("error", (err) => {
			if (this.child !== proc) return;
			this.rejectAllPending(new Error(`MCP stdio stdin error: ${err.message}`));
		});

		proc.once("error", (err) => {
			if (this.child === proc) {
				this.child = undefined;
			}
			this.rejectAllPending(new Error(`MCP stdio process error: ${err.message}`));
		});

		proc.once("exit", (code, sig) => {
			if (this.child === proc) {
				this.child = undefined;
			}
			const detail = sig ? `signal ${sig}` : `code ${code ?? "unknown"}`;
			// Child stderr can contain credentials; keep it out of model-visible errors.
			this.rejectAllPending(new Error(`MCP stdio process exited (${detail})`));
		});

		return proc;
	}

	private handleStdoutChunk(chunk: Buffer): void {
		this.stdoutChunks.push(chunk);
		this.stdoutBufferedBytes += chunk.byteLength;

		if (this.stdoutBufferedBytes > this.maxResponseBytes) {
			const proc = this.child;
			this.stdoutChunks = [];
			this.stdoutBufferedBytes = 0;
			this.rejectAllPending(new Error(`MCP stdio response exceeded limit of ${this.maxResponseBytes} bytes`));
			try {
				proc?.kill();
			} catch {
				// ignore
			}
			return;
		}

		const combined = Buffer.concat(this.stdoutChunks);
		let start = 0;
		for (;;) {
			const nl = combined.indexOf(0x0a, start);
			if (nl === -1) break;
			const lineBuf = combined.subarray(start, nl);
			start = nl + 1;
			const line = lineBuf.toString("utf8").replace(/\r$/, "").trim();
			if (!line) continue;
			this.dispatchStdoutLine(line);
		}

		if (start > 0) {
			const remaining = combined.subarray(start);
			this.stdoutChunks = remaining.byteLength > 0 ? [Buffer.from(remaining)] : [];
			this.stdoutBufferedBytes = remaining.byteLength;
		}
	}

	private dispatchStdoutLine(line: string): void {
		let parsed: unknown;
		try {
			parsed = JSON.parse(line);
		} catch {
			return;
		}
		if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return;
		const msg = parsed as Partial<McpJsonRpcResponse>;
		if (msg.jsonrpc !== "2.0" || msg.id === undefined || msg.id === null) return;
		const pending = this.pending.get(String(msg.id));
		if (!pending) return;
		pending.resolve(msg as McpJsonRpcResponse);
	}

	private rejectAllPending(error: Error): void {
		const entries = Array.from(this.pending.values());
		for (const entry of entries) {
			entry.reject(error);
		}
	}
}

export function isMcpDescriptorReadOnly(
	serverConfig: Pick<McpServerConfig, "readOnly" | "readOnlyTools">,
	descriptor: Pick<McpToolDescriptor, "name" | "annotations">,
): boolean {
	if (descriptor.annotations?.readOnlyHint === true) return true;
	if (serverConfig.readOnly === true) return true;
	if (serverConfig.readOnlyTools?.some((pattern) => matchesToolPattern(pattern, descriptor.name)) === true) {
		return true;
	}
	return false;
}

interface ManagedMcpServer {
	readonly config: McpServerConfig;
	readonly transport: McpTransport;
	initialized: boolean;
	tools: McpToolDescriptor[];
	lastDiscoveredAt?: number;
	lastError?: string;
	inFlightDiscovery?: Promise<readonly McpToolDescriptor[]>;
}

/**
 * Manages multiple lazily-initialized MCP servers with metadata caching and single-flight discovery.
 */
export class McpRegistry {
	private readonly servers = new Map<string, ManagedMcpServer>();
	private readonly now: () => number;
	private nextRpcId = 1;

	constructor(options?: { readonly now?: () => number; readonly servers?: readonly McpServerConfig[] }) {
		this.now = options?.now ?? (() => Date.now());
		for (const cfg of options?.servers ?? []) {
			this.registerServer(cfg);
		}
	}

	registerServer(config: McpServerConfig): void {
		if (!SAFE_SERVER_NAME.test(config.name)) {
			throw new Error(`Invalid MCP server name "${config.name}". Must match ${SAFE_SERVER_NAME.source}.`);
		}
		const transport =
			config.transport ??
			(config.url
				? new HttpMcpTransport({
						url: config.url,
						headers: config.headers,
						timeoutMs: config.timeoutMs,
					})
				: config.command
					? new StdioMcpTransport({
							command: config.command,
							args: config.args,
							env: config.env,
							cwd: config.cwd,
							timeoutMs: config.timeoutMs,
						})
					: undefined);
		if (!transport) {
			throw new Error(`MCP server "${config.name}" requires "url", "command", or "transport".`);
		}
		this.servers.set(config.name, {
			config,
			transport,
			initialized: false,
			tools: [],
		});
	}

	hasServers(): boolean {
		return this.servers.size > 0;
	}

	listServers(): McpServerSummary[] {
		return Array.from(this.servers.values())
			.map((entry) => ({
				name: entry.config.name,
				...(entry.config.description ? { description: entry.config.description } : {}),
				connected: entry.initialized,
				discoveredTools: entry.tools.length,
				readOnly: entry.config.readOnly === true,
				...(entry.lastDiscoveredAt !== undefined ? { lastDiscoveredAt: entry.lastDiscoveredAt } : {}),
				...(entry.lastError ? { lastError: entry.lastError } : {}),
			}))
			.sort((a, b) => a.name.localeCompare(b.name));
	}

	getCachedTools(serverName?: string): Array<{ readonly serverName: string; readonly tool: McpToolDescriptor }> {
		const out: Array<{ readonly serverName: string; readonly tool: McpToolDescriptor }> = [];
		for (const [name, entry] of this.servers.entries()) {
			if (serverName !== undefined && name !== serverName) continue;
			for (const tool of entry.tools) {
				out.push({ serverName: name, tool });
			}
		}
		return out;
	}

	isToolDescriptorReadOnly(serverName: string, descriptor: Pick<McpToolDescriptor, "name" | "annotations">): boolean {
		const entry = this.servers.get(serverName);
		if (!entry) {
			return descriptor.annotations?.readOnlyHint === true;
		}
		return isMcpDescriptorReadOnly(entry.config, descriptor);
	}

	isToolReadOnly(registeredToolName: string): boolean {
		for (const [serverName, entry] of this.servers.entries()) {
			for (const tool of entry.tools) {
				if (formatMcpToolName(serverName, tool.name) === registeredToolName) {
					return isMcpDescriptorReadOnly(entry.config, tool);
				}
			}
		}
		return false;
	}

	async discoverTools(
		serverName: string,
		options?: { readonly forceRefresh?: boolean; readonly signal?: AbortSignal },
	): Promise<readonly McpToolDescriptor[]> {
		const entry = this.servers.get(serverName);
		if (!entry) {
			throw new Error(`Unknown MCP server "${serverName}"`);
		}

		const ttl = entry.config.cacheTtlMs ?? DEFAULT_CACHE_TTL_MS;
		if (
			!options?.forceRefresh &&
			entry.lastDiscoveredAt !== undefined &&
			this.now() - entry.lastDiscoveredAt < ttl
		) {
			return entry.tools;
		}

		if (entry.inFlightDiscovery) {
			return entry.inFlightDiscovery;
		}

		const run = (async () => {
			try {
				await this.ensureInitialized(entry, options?.signal);
				const resp = await this.rpc(entry, "tools/list", {}, options?.signal);
				const rawTools = (resp as { tools?: unknown } | undefined)?.tools;
				const parsed: McpToolDescriptor[] = [];
				if (Array.isArray(rawTools)) {
					for (const item of rawTools) {
						if (!item || typeof item !== "object") continue;
						const rec = item as Record<string, unknown>;
						if (typeof rec.name !== "string" || !SAFE_TOOL_NAME.test(rec.name)) continue;
						const inputSchema =
							rec.inputSchema && typeof rec.inputSchema === "object" && !Array.isArray(rec.inputSchema)
								? (rec.inputSchema as Record<string, unknown>)
								: { type: "object", properties: {} };
						const ann =
							rec.annotations && typeof rec.annotations === "object" && !Array.isArray(rec.annotations)
								? (rec.annotations as McpToolAnnotations)
								: undefined;
						parsed.push({
							name: rec.name,
							description: typeof rec.description === "string" ? rec.description : `MCP tool ${rec.name}`,
							inputSchema,
							...(ann ? { annotations: ann } : {}),
						});
					}
				}
				entry.tools = parsed;
				entry.lastDiscoveredAt = this.now();
				entry.lastError = undefined;
				return entry.tools;
			} catch (error) {
				// Upstream text can echo response bodies; keep only a short diagnostic.
				entry.lastError = (error instanceof Error ? error.message : String(error)).slice(0, MAX_LAST_ERROR_CHARS);
				throw error;
			} finally {
				entry.inFlightDiscovery = undefined;
			}
		})();

		entry.inFlightDiscovery = run;
		return run;
	}

	async callTool(
		serverName: string,
		toolName: string,
		args: Record<string, unknown>,
		signal?: AbortSignal,
	): Promise<McpToolCallResult> {
		const entry = this.servers.get(serverName);
		if (!entry) {
			throw new Error(`Unknown MCP server "${serverName}"`);
		}
		await this.ensureInitialized(entry, signal);
		const result = await this.rpc(
			entry,
			"tools/call",
			{
				name: toolName,
				arguments: args,
			},
			signal,
		);
		const rec = (result && typeof result === "object" ? result : {}) as Record<string, unknown>;
		const rawContent = Array.isArray(rec.content) ? (rec.content as McpContentItem[]) : [];
		return {
			content: rawContent,
			...(rec.isError === true ? { isError: true } : {}),
			...(rec.structuredContent !== undefined ? { structuredContent: rec.structuredContent } : {}),
		};
	}

	async close(): Promise<void> {
		for (const entry of this.servers.values()) {
			await entry.transport.close?.();
		}
	}

	private async ensureInitialized(entry: ManagedMcpServer, signal?: AbortSignal): Promise<void> {
		if (entry.initialized) {
			// A stdio server may have exited and been respawned since `initialize`; a new
			// process must complete the handshake before it accepts tool calls.
			if (entry.transport.alive?.() === false) entry.initialized = false;
			else return;
		}
		await this.rpc(
			entry,
			"initialize",
			{
				protocolVersion: "2025-03-26",
				capabilities: {},
				clientInfo: { name: "helios-piharness", version: "0.1.0" },
			},
			signal,
		);
		entry.initialized = true;
	}

	private async rpc(
		entry: ManagedMcpServer,
		method: string,
		params: Record<string, unknown>,
		signal?: AbortSignal,
	): Promise<unknown> {
		const request: McpJsonRpcRequest = {
			jsonrpc: "2.0",
			id: this.nextRpcId++,
			method,
			params,
		};
		const response = await entry.transport.send(request, signal);
		if (response.error) {
			throw new Error(`MCP error (${response.error.code}): ${response.error.message}`);
		}
		return response.result;
	}
}

/** Parses `MCP_SERVERS` JSON env var (`[{ name, url | command, args?, env?, cwd?, headers?, timeoutMs?, readOnly?, readOnlyTools?, description? }]`). */
export function parseMcpServersEnv(raw: string | undefined): McpServerConfig[] {
	if (!raw || raw.trim() === "") return [];
	let parsed: unknown;
	try {
		parsed = JSON.parse(raw);
	} catch (error) {
		throw new Error(`Invalid MCP_SERVERS JSON: ${error instanceof Error ? error.message : String(error)}`);
	}
	if (!Array.isArray(parsed)) {
		throw new Error("MCP_SERVERS must be a JSON array of server objects");
	}
	const out: McpServerConfig[] = [];
	for (const item of parsed) {
		if (!item || typeof item !== "object" || Array.isArray(item)) {
			throw new Error("Each MCP_SERVERS entry must be an object");
		}
		const rec = item as Record<string, unknown>;
		if (typeof rec.name !== "string" || rec.name.trim() === "") {
			throw new Error("Each MCP_SERVERS entry requires a non-empty string 'name'");
		}
		const hasUrl = typeof rec.url === "string" && rec.url.trim() !== "";
		const hasCommand = typeof rec.command === "string" && rec.command.trim() !== "";
		if (!hasUrl && !hasCommand) {
			throw new Error(`MCP_SERVERS entry "${rec.name}" requires either string 'url' or string 'command'`);
		}
		const headers: Record<string, string> | undefined =
			rec.headers && typeof rec.headers === "object" && !Array.isArray(rec.headers)
				? Object.fromEntries(
						Object.entries(rec.headers as Record<string, unknown>)
							.filter(([, v]) => typeof v === "string")
							.map(([k, v]) => [k, v as string]),
					)
				: undefined;
		const env: Record<string, string> | undefined =
			rec.env && typeof rec.env === "object" && !Array.isArray(rec.env)
				? Object.fromEntries(
						Object.entries(rec.env as Record<string, unknown>)
							.filter(([, v]) => typeof v === "string")
							.map(([k, v]) => [k, v as string]),
					)
				: undefined;
		const args: string[] | undefined = Array.isArray(rec.args)
			? rec.args.filter((v): v is string => typeof v === "string")
			: undefined;
		const readOnlyTools: string[] | undefined = Array.isArray(rec.readOnlyTools)
			? rec.readOnlyTools
					.filter((v): v is string => typeof v === "string")
					.map((v) => v.trim())
					.filter((v) => v.length > 0)
			: undefined;

		out.push({
			name: rec.name,
			...(hasUrl ? { url: validateMcpServerUrl(rec.url as string) } : {}),
			...(hasCommand ? { command: (rec.command as string).trim() } : {}),
			...(args ? { args } : {}),
			...(env ? { env } : {}),
			...(typeof rec.cwd === "string" && rec.cwd.trim() !== "" ? { cwd: rec.cwd } : {}),
			...(headers ? { headers } : {}),
			...(typeof rec.timeoutMs === "number" && rec.timeoutMs > 0 ? { timeoutMs: rec.timeoutMs } : {}),
			...(typeof rec.cacheTtlMs === "number" && rec.cacheTtlMs > 0 ? { cacheTtlMs: rec.cacheTtlMs } : {}),
			...(typeof rec.readOnly === "boolean" ? { readOnly: rec.readOnly } : {}),
			...(readOnlyTools && readOnlyTools.length > 0 ? { readOnlyTools } : {}),
			...(typeof rec.description === "string" ? { description: rec.description } : {}),
		});
	}
	return out;
}
