/**
 * Wire protocol between an embedding desktop host and the harness sidecar process.
 *
 * One JSON object per LF-terminated line on stdin (host -> sidecar) and stdout (sidecar -> host). stderr carries
 * redacted diagnostics only. There is no network listener: the only party that can talk to the sidecar is the
 * process that spawned it.
 *
 * Secrets never travel on the wire. The model API key reaches the sidecar through its environment at spawn.
 */

import type { ThinkingLevelSetting } from "../contracts/harness-port.js";
import type { CustomProviderConfig } from "../runtime/custom-provider.js";

export const EMBEDDED_PROTOCOL_VERSION = 1;

const VALID_THINKING_LEVELS: ReadonlySet<string> = new Set(["off", "minimal", "low", "medium", "high", "xhigh", "max"]);

/** Upper bounds that keep a hostile or buggy peer from exhausting memory. */
export const EMBEDDED_LIMITS = {
	maxLineBytes: 4 * 1024 * 1024,
	maxMessageChars: 400_000,
	maxTools: 64,
	maxToolSchemaBytes: 16 * 1024,
	maxToolDescriptionChars: 2_000,
	maxToolResultChars: 200_000,
	maxTurns: 200,
	maxHistoryTurns: 200,
	defaultHistoryChars: 16_000,
} as const;

export interface HostToolSpec {
	readonly name: string;
	readonly description: string;
	/** JSON Schema (object) for the tool arguments. */
	readonly parameters: Readonly<Record<string, unknown>>;
	/** True when the tool cannot change anything outside the conversation (allowed in read-only Plan Mode). */
	readonly readOnly?: boolean;
}

/** Everything one run needs. Sent once, after the sidecar reports `ready`. */
export interface RunRequest {
	readonly type: "run";
	readonly runId: string;
	/** Chat mode omits the agent tool packs. Existing hosts default to agent mode. */
	readonly mode?: "agent" | "chat";
	/** Completed exchanges, oldest first. Only supported for isolated chat runs. */
	readonly history?: readonly { readonly user: string; readonly assistant: string }[];
	readonly historyChars?: number;
	/** The current request is never truncated to make room for history. */
	readonly message: string;
	/** App-authored instructions appended to the harness's static system prompt. */
	readonly instructions?: string;
	readonly maxTurns?: number;
	readonly thinkingLevel?: ThinkingLevelSetting;
	readonly modelTimeoutMs?: number;
	readonly modelMaxRetries?: number;
	readonly subagents?: boolean;
	readonly provider: Omit<CustomProviderConfig, "apiKey">;
	readonly tools: readonly HostToolSpec[];
}

export interface ToolResultMessage {
	readonly type: "tool_result";
	readonly callId: string;
	readonly isError: boolean;
	readonly content: string;
}

export type HostMessage = RunRequest | ToolResultMessage | { readonly type: "abort" };

export type SidecarMessage =
	| { readonly type: "ready"; readonly protocol: number }
	| { readonly type: "text"; readonly delta: string }
	/** A tool the harness runs itself (plan, artifacts, subagents, ...). Shown for transparency only. */
	| { readonly type: "tool_start"; readonly callId: string; readonly name: string }
	| {
			readonly type: "tool_end";
			readonly callId: string;
			readonly name: string;
			readonly isError: boolean;
			readonly output: string;
	  }
	/** The harness asks the host to execute one of the host's tools. The host answers with `tool_result`. */
	| {
			readonly type: "host_tool";
			readonly callId: string;
			readonly name: string;
			readonly args: Readonly<Record<string, unknown>>;
	  }
	| { readonly type: "usage"; readonly input: number; readonly output: number; readonly omittedTurns?: number }
	| {
			readonly type: "done";
			readonly status: "done" | "unanswered";
			readonly answer: string;
			readonly reason?: string;
			readonly detail?: string;
	  }
	| { readonly type: "error"; readonly message: string };

const TOOL_NAME = /^[A-Za-z][A-Za-z0-9_-]{0,63}$/;
const RUN_ID = /^[A-Za-z0-9_-]{1,128}$/;

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function str(value: unknown, field: string, max: number): string {
	if (typeof value !== "string") throw new Error(`${field} must be a string`);
	if (value.length > max) throw new Error(`${field} is too long`);
	return value;
}

function bool(value: unknown, field: string): boolean {
	if (typeof value !== "boolean") throw new Error(`${field} must be a boolean`);
	return value;
}

export function isValidToolName(name: string): boolean {
	return TOOL_NAME.test(name);
}

function parseTool(raw: unknown, index: number): HostToolSpec {
	if (!isRecord(raw)) throw new Error(`tools[${index}] must be an object`);
	const name = str(raw.name, `tools[${index}].name`, 64);
	if (!isValidToolName(name)) throw new Error(`tools[${index}].name is not a valid tool name`);
	const description = str(raw.description ?? "", `tools[${index}].description`, EMBEDDED_LIMITS.maxToolDescriptionChars);
	const parameters = raw.parameters;
	if (!isRecord(parameters)) throw new Error(`tools[${index}].parameters must be a JSON Schema object`);
	if (parameters.type !== "object") throw new Error(`tools[${index}].parameters must describe an object`);
	if (Buffer.byteLength(JSON.stringify(parameters), "utf8") > EMBEDDED_LIMITS.maxToolSchemaBytes) {
		throw new Error(`tools[${index}].parameters is too large`);
	}
	const readOnly = raw.readOnly === undefined ? false : bool(raw.readOnly, `tools[${index}].readOnly`);
	return { name, description, parameters, readOnly };
}

function parseRun(raw: Record<string, unknown>): RunRequest {
	const runId = str(raw.runId, "runId", 128);
	if (!RUN_ID.test(runId)) throw new Error("runId has invalid characters");
	const message = str(raw.message, "message", EMBEDDED_LIMITS.maxMessageChars);
	if (!message.trim()) throw new Error("message must not be empty");
	const instructions =
		raw.instructions === undefined ? undefined : str(raw.instructions, "instructions", EMBEDDED_LIMITS.maxMessageChars);
	let maxTurns: number | undefined;
	if (raw.maxTurns !== undefined) {
		if (typeof raw.maxTurns !== "number" || !Number.isInteger(raw.maxTurns) || raw.maxTurns < 1) {
			throw new Error("maxTurns must be a positive integer");
		}
		maxTurns = Math.min(raw.maxTurns, EMBEDDED_LIMITS.maxTurns);
	}
	const provider = raw.provider;
	if (!isRecord(provider)) throw new Error("provider must be an object");
	if (provider.apiKey !== undefined) throw new Error("provider.apiKey must not be sent on the wire");
	const api = provider.api;
	if (api !== "openai-responses" && api !== "openai-completions" && api !== "anthropic-messages") {
		throw new Error("provider.api is not supported");
	}
	const numberOrUndefined = (value: unknown, field: string): number | undefined => {
		if (value === undefined || value === null) return undefined;
		if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) throw new Error(`${field} must be positive`);
		return value;
	};
	const contextWindow = numberOrUndefined(provider.contextWindow, "provider.contextWindow");
	const maxTokens = numberOrUndefined(provider.maxTokens, "provider.maxTokens");
	let temperature: number | undefined;
	if (provider.temperature !== undefined && provider.temperature !== null) {
		if (
			typeof provider.temperature !== "number" ||
			!Number.isFinite(provider.temperature) ||
			provider.temperature < 0 ||
			provider.temperature > 2
		) {
			throw new Error("provider.temperature must be between 0 and 2");
		}
		temperature = provider.temperature;
	}
	let thinkingLevel: ThinkingLevelSetting | undefined;
	if (raw.thinkingLevel !== undefined && raw.thinkingLevel !== null) {
		if (typeof raw.thinkingLevel !== "string" || !VALID_THINKING_LEVELS.has(raw.thinkingLevel)) {
			throw new Error("thinkingLevel is not supported");
		}
		thinkingLevel = raw.thinkingLevel as ThinkingLevelSetting;
	}
	const modelTimeoutMs = numberOrUndefined(raw.modelTimeoutMs, "modelTimeoutMs");
	let modelMaxRetries: number | undefined;
	if (raw.modelMaxRetries !== undefined && raw.modelMaxRetries !== null) {
		if (
			typeof raw.modelMaxRetries !== "number" ||
			!Number.isInteger(raw.modelMaxRetries) ||
			raw.modelMaxRetries < 0 ||
			raw.modelMaxRetries > 10
		) {
			throw new Error("modelMaxRetries must be an integer between 0 and 10");
		}
		modelMaxRetries = raw.modelMaxRetries;
	}
	const subagents = raw.subagents === undefined ? undefined : bool(raw.subagents, "subagents");
	const reasoning = provider.reasoning === undefined ? false : bool(provider.reasoning, "provider.reasoning");
	let thinkingLevelMap: CustomProviderConfig["thinkingLevelMap"];
	if (provider.thinkingLevelMap !== undefined) {
		if (!isRecord(provider.thinkingLevelMap)) throw new Error("provider.thinkingLevelMap must be an object");
		const entries = Object.entries(provider.thinkingLevelMap);
		for (const [level, effort] of entries) {
			if (!VALID_THINKING_LEVELS.has(level) ||
				(effort !== null && (typeof effort !== "string" || !effort.trim() || effort.length > 64))) {
				throw new Error("provider.thinkingLevelMap contains an invalid level or effort");
			}
		}
		thinkingLevelMap = Object.fromEntries(entries);
	}
	const tools = raw.tools === undefined ? [] : raw.tools;
	if (!Array.isArray(tools)) throw new Error("tools must be an array");
	if (tools.length > EMBEDDED_LIMITS.maxTools) throw new Error("too many tools");
	const mode = raw.mode;
	if (mode !== undefined && mode !== "agent" && mode !== "chat") throw new Error("unsupported run mode");
	if (mode === "chat" && (tools.length || subagents)) throw new Error("chat mode cannot use tools or subagents");
	if (mode !== "chat" && (raw.history !== undefined || raw.historyChars !== undefined)) {
		throw new Error("history requires chat mode");
	}
	const historyChars = raw.historyChars;
	if (historyChars !== undefined && (typeof historyChars !== "number" || !Number.isInteger(historyChars) ||
		historyChars < 0 || historyChars > EMBEDDED_LIMITS.maxMessageChars)) {
		throw new Error("historyChars is outside the supported range");
	}
	let history: RunRequest["history"];
	if (raw.history !== undefined) {
		if (!Array.isArray(raw.history) || raw.history.length > EMBEDDED_LIMITS.maxHistoryTurns) {
			throw new Error("history must be a bounded array of turns");
		}
		history = raw.history.map((turn) => {
			if (!isRecord(turn)) throw new Error("invalid history turn");
			const user = str(turn.user, "history.user", EMBEDDED_LIMITS.maxMessageChars);
			const assistant = str(turn.assistant, "history.assistant", EMBEDDED_LIMITS.maxMessageChars);
			if (!user.trim() || !assistant.trim()) throw new Error("history requires complete turns");
			return { user, assistant };
		});
	}
	const parsedTools = tools.map(parseTool);
	if (new Set(parsedTools.map((tool) => tool.name)).size !== parsedTools.length) {
		throw new Error("tool names must be unique");
	}
	return {
		type: "run",
		runId,
		message,
		...(mode !== undefined ? { mode } : {}),
		...(history ? { history } : {}),
		...(historyChars !== undefined ? { historyChars } : {}),
		...(instructions !== undefined ? { instructions } : {}),
		...(maxTurns !== undefined ? { maxTurns } : {}),
		...(thinkingLevel !== undefined ? { thinkingLevel } : {}),
		...(modelTimeoutMs !== undefined ? { modelTimeoutMs: Math.min(Math.max(1, Math.floor(modelTimeoutMs)), 3_600_000) } : {}),
		...(modelMaxRetries !== undefined ? { modelMaxRetries } : {}),
		...(subagents !== undefined ? { subagents } : {}),
		provider: {
			id: str(provider.id, "provider.id", 64),
			api,
			baseUrl: str(provider.baseUrl, "provider.baseUrl", 2_048),
			modelId: str(provider.modelId, "provider.modelId", 256),
			...(typeof provider.displayName === "string" ? { displayName: provider.displayName.slice(0, 80) } : {}),
			...(typeof provider.modelName === "string" ? { modelName: provider.modelName.slice(0, 160) } : {}),
			...(contextWindow !== undefined ? { contextWindow } : {}),
			...(maxTokens !== undefined ? { maxTokens } : {}),
			...(reasoning ? { reasoning: true } : {}),
			...(thinkingLevelMap !== undefined ? { thinkingLevelMap } : {}),
			...(temperature !== undefined ? { temperature } : {}),
		},
		tools: parsedTools,
	};
}

/** Parses one host line. Throws an `Error` with a short, safe message when the line is not a valid message. */
export function parseHostMessage(line: string): HostMessage {
	let raw: unknown;
	try {
		raw = JSON.parse(line);
	} catch {
		throw new Error("not valid JSON");
	}
	if (!isRecord(raw)) throw new Error("message must be an object");
	switch (raw.type) {
		case "run":
			return parseRun(raw);
		case "tool_result":
			return {
				type: "tool_result",
				callId: str(raw.callId, "callId", 200),
				isError: bool(raw.isError, "isError"),
				content: str(raw.content, "content", EMBEDDED_LIMITS.maxToolResultChars),
			};
		case "abort":
			return { type: "abort" };
		default:
			throw new Error("unknown message type");
	}
}

export function encodeSidecarMessage(message: SidecarMessage): string {
	return `${JSON.stringify(message)}\n`;
}
