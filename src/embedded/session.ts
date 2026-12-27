import { mkdirSync } from "node:fs";
import path from "node:path";
import { bootstrapHarness, type BootstrapHarnessOptions, type BootstrappedHarness } from "../index.js";
import { AgentProfileRegistry, DEFAULT_AGENT_PROFILES } from "../harness/agent-profiles.js";
import { customProviderModelSpec, validateCustomProvider, validateCustomThinkingLevel } from "../runtime/custom-provider.js";
import type { HarnessEvent } from "../contracts/harness-port.js";
import { redactConfiguredApiKey } from "../security/secret-redactor.js";
import { createHostToolPack, HOST_TOOL_PACK_NAME, type HostToolBridge, type HostToolOutcome } from "./host-tools.js";
import {
	EMBEDDED_LIMITS,
	EMBEDDED_PROTOCOL_VERSION,
	parseHostMessage,
	type HostMessage,
	type RunRequest,
	type SidecarMessage,
} from "./protocol.js";

export interface EmbeddedSessionOptions {
	/** Host messages, one decoded line at a time. Ends when the host closes the pipe. */
	readonly lines: AsyncIterable<string>;
	readonly write: (message: SidecarMessage) => void;
	/** Model API key; never logged and never written to the wire. */
	readonly apiKey?: string;
	/** Scratch directory owned by the host for this run (artifacts). Deleted by the host afterwards. */
	readonly dataDir: string;
	/** Read-only catalogue of `SKILL.md` skills shipped with the app. */
	readonly skillsDir: string;
	/** Extra bootstrap options (tests inject offline models here). Never set by the production entry point. */
	readonly bootstrap?: Partial<BootstrapHarnessOptions>;
}

const TENANT = {
	tenantId: "helios",
	userId: "local",
	// No memory:* or domain:* grants: the host keeps its own approval-gated memory. `mcp:*` is granted because the
	// guard maps every tool named `mcp_*` to it, and hosts name their own integration tools that way; the harness
	// itself has no MCP servers configured here and the host still approves every call.
	permissions: ["artifacts:read", "skills:read", "subagent:spawn", "advisor:consult", "mcp:read", "mcp:write"],
} as const;

const EMBEDDED_STATIC_SYSTEM_PROMPT = [
	"You are a durable, tool-using assistant running inside the Helios AI desktop workspace.",
	"Follow these core operating principles:",
	"1. Use tools deliberately and prefer read-only tools before mutating state.",
	"2. When a tool output is offloaded to an artifact, use `artifact_read` to inspect relevant slices.",
	"3. Read relevant skills via `skill_read` only when a listed skill matches the current task.",
	"4. Be concise, accurate, and transparent about errors or authorization blocks.",
	"5. For a task with 3 or more steps, call `plan_set` first, keep it current with `plan_update` (a blocked step needs a reason), and use `plan_view` to re-orient after long tool sequences.",
].join("\n");

const BUILT_IN_PACKS_BASE = ["artifacts", "planning"] as const;

class BridgeClosedError extends Error {
	constructor(reason: string) {
		super(reason);
		this.name = "BridgeClosedError";
	}
}

/** Request/response multiplexer for host tool calls. */
class PendingHostCalls implements HostToolBridge {
	private readonly pending = new Map<
		string,
		{ resolve: (outcome: HostToolOutcome) => void; reject: (error: Error) => void }
	>();
	private closedReason: string | undefined;

	constructor(private readonly send: (message: SidecarMessage) => void) {}

	async call(
		callId: string,
		name: string,
		args: Readonly<Record<string, unknown>>,
		signal?: AbortSignal,
	): Promise<HostToolOutcome> {
		if (this.closedReason !== undefined) throw new BridgeClosedError(this.closedReason);
		if (signal?.aborted) throw new BridgeClosedError("The tool was cancelled.");
		if (this.pending.has(callId)) throw new Error("Duplicate host tool call id.");
		return new Promise<HostToolOutcome>((resolve, reject) => {
			const remove = () => {
				signal?.removeEventListener("abort", onAbort);
				this.pending.delete(callId);
			};
			const fail = (error: Error) => {
				remove();
				reject(error);
			};
			const onAbort = () => fail(new BridgeClosedError("The tool was cancelled."));
			this.pending.set(callId, {
				resolve: (outcome) => {
					remove();
					resolve(outcome);
				},
				reject: fail,
			});
			signal?.addEventListener("abort", onAbort, { once: true });
			try {
				this.send({ type: "host_tool", callId, name, args });
			} catch (error) {
				remove();
				reject(error);
			}
		});
	}

	/** Returns false for an id nobody is waiting for (late or forged reply). */
	settle(callId: string, outcome: HostToolOutcome): boolean {
		const entry = this.pending.get(callId);
		if (!entry) return false;
		entry.resolve(outcome);
		return true;
	}

	close(reason: string): void {
		this.closedReason ??= reason;
		for (const entry of this.pending.values()) entry.reject(new BridgeClosedError(reason));
	}
}

function totalUsage(usage: Awaited<ReturnType<BootstrappedHarness["harness"]["getUsage"]>>): {
	input: number;
	output: number;
} {
	let input = 0;
	let output = 0;
	for (const bucket of Object.values(usage.models)) {
		input += bucket.input + bucket.cacheRead + bucket.cacheWrite;
		output += bucket.output;
	}
	return { input, output };
}

interface ToolNotice {
	readonly id: string;
	readonly name: string;
	ended: boolean;
	taskId?: string;
}

/**
 * Translates harness watch events into sidecar messages. Host tools are skipped: the host already knows them.
 *
 * Streamed text is reconciled against each committed assistant message, so the deltas the host receives always add
 * up to exactly what the model said, even when the provider answered faster than the watcher publishes partial
 * state (the harness may then report the message only once it is committed).
 */
export class EventForwarder {
	private readonly tools = new Map<string, ToolNotice>();
	private toolSequence = 0;
	private readonly seenEntries = new Set<string>();
	/** Text already forwarded for the assistant message currently being streamed. */
	private streamed = "";
	/** A retry diverged from already-streamed text; hold further deltas until the committed entry arrives. */
	private retryHeld = false;
	private idle = false;
	private onUpdate?: () => void;

	constructor(
		private readonly send: (message: SidecarMessage) => void,
		private readonly hostTools: ReadonlySet<string>,
	) {}

	hasEntry(entryId: string): boolean {
		return this.seenEntries.has(entryId);
	}

	isIdle(): boolean {
		return this.idle;
	}

	setUpdateListener(listener: (() => void) | undefined): void {
		this.onUpdate = listener;
	}

	private emitText(delta: string): void {
		if (delta) this.send({ type: "text", delta });
	}

	private startTool(providerCallId: string, name: string): ToolNotice {
		// Providers can reuse their call IDs across turns. The host tracks this invocation's ID.
		const tool: ToolNotice = { id: `sidecar-tool-${++this.toolSequence}`, name, ended: false };
		this.tools.set(providerCallId, tool);
		this.send({ type: "tool_start", callId: tool.id, name });
		return tool;
	}

	private finishTool(tool: ToolNotice, isError: boolean, output: string): void {
		tool.ended = true;
		this.send({
			type: "tool_end",
			callId: tool.id,
			name: tool.name,
			isError,
			output: output.slice(0, EMBEDDED_LIMITS.maxToolResultChars),
		});
	}

	/** Closes any built-in tool calls that started but never reached a terminal state before run end. */
	flushOpenTools(reason = "The tool did not finish before the run ended."): void {
		for (const tool of this.tools.values()) {
			if (!tool.ended) this.finishTool(tool, true, reason);
		}
	}

	handle(event: HarnessEvent): void {
		if (event.type === "run_status") {
			this.idle = !event.busy;
			this.onUpdate?.();
			return;
		}
		if (event.type === "text_delta") {
			// Text already sent to the host cannot be retracted (the protocol has no reset message), so a
			// retry that diverges from it must not compound the corruption: hold every further delta and
			// keep `streamed` anchored to what the host actually received until the committed entry lands.
			if (this.retryHeld) return;
			if (event.fullText.startsWith(this.streamed)) {
				this.emitText(event.fullText.slice(this.streamed.length));
				this.streamed = event.fullText;
			} else if (this.streamed === "") {
				this.emitText(event.fullText || event.delta);
				this.streamed = event.fullText;
			} else {
				this.retryHeld = true;
			}
			return;
		}
		if (event.type === "entry_appended") {
			if (this.seenEntries.has(event.entry.id)) return;
			this.seenEntries.add(event.entry.id);
			if (event.entry.role === "assistant") {
				const text = event.entry.text ?? "";
				if (text.startsWith(this.streamed)) this.emitText(text.slice(this.streamed.length));
				else if (this.streamed === "") this.emitText(text);
				this.streamed = "";
				this.retryHeld = false;
			} else if (
				event.entry.role === "toolResult" &&
				event.entry.toolCallId &&
				event.entry.toolName &&
				!this.hostTools.has(event.entry.toolName)
			) {
				const previous = this.tools.get(event.entry.toolCallId);
				const tool = previous && !previous.ended ? previous : this.startTool(event.entry.toolCallId, event.entry.toolName);
				this.finishTool(tool, event.entry.isError === true, event.entry.text ?? "");
			}
			this.onUpdate?.();
			return;
		}
		if (event.type !== "tool_update") return;
		const slot = event.slot;
		if (this.hostTools.has(slot.toolName)) return;
		if (slot.entryId !== undefined && this.seenEntries.has(slot.entryId)) return;
		const previous = this.tools.get(slot.callId);
		if (previous?.ended && slot.taskId === previous.taskId && (slot.taskId !== undefined || slot.status === "done")) return;
		const tool = previous && !previous.ended ? previous : this.startTool(slot.callId, slot.toolName);
		if (slot.taskId !== undefined) tool.taskId = slot.taskId;
		// Committed results are forwarded by entry_appended, which carries their error flag.
		if (slot.status === "done" && slot.entryId === undefined) {
			this.finishTool(tool, true, slot.output ?? "");
		}
	}
}

/**
 * Runs exactly one agent run, then returns the process exit code. The host sends `run` first, then answers
 * `host_tool` requests with `tool_result` and may `abort` at any time.
 */
export async function runEmbeddedSession(options: EmbeddedSessionOptions): Promise<number> {
	const { write } = options;
	write({ type: "ready", protocol: EMBEDDED_PROTOCOL_VERSION });

	const bridge = new PendingHostCalls(write);
	const abort = new AbortController();
	let runStarted = false;
	let resolveRun: ((request: RunRequest | undefined) => void) | undefined;
	const runArrived = new Promise<RunRequest | undefined>((resolve) => {
		resolveRun = resolve;
	});
	let abortHandler: (() => void) | undefined;
	let inputClosed = false;
	let protocolError: string | undefined;

	const handle = (message: HostMessage): void => {
		switch (message.type) {
			case "run":
				if (runStarted) {
					throw new Error("A second run was sent to a single-run session.");
				}
				runStarted = true;
				resolveRun?.(message);
				return;
			case "tool_result":
				bridge.settle(message.callId, { isError: message.isError, content: message.content });
				return;
			case "abort":
				abort.abort();
				abortHandler?.();
		}
	};

	// Read the host's messages for the whole session.
	const reader = (async () => {
		try {
			for await (const line of options.lines) {
				if (!line.trim()) continue;
				handle(parseHostMessage(line));
				if (!runStarted && abort.signal.aborted) {
					write({ type: "done", status: "unanswered", answer: "", reason: "aborted" });
					return;
				}
			}
		} catch (error) {
			protocolError = `Invalid host message: ${error instanceof Error ? error.message : "unknown error"}`;
		} finally {
			// The host closed the pipe (it exited, or is done with us): nothing can answer tool calls any more.
			inputClosed = true;
			bridge.close("The host closed its connection.");
			abort.abort();
			abortHandler?.();
			resolveRun?.(undefined);
		}
	})();

	const request = await runArrived;
	if (!request) {
		await reader;
		if (protocolError) write({ type: "error", message: redactConfiguredApiKey(protocolError, options.apiKey) });
		return protocolError ? 1 : 0;
	}

	let runtime: BootstrappedHarness | undefined;
	try {
		validateCustomProvider({ ...request.provider, apiKey: undefined });
		const chat = request.mode === "chat";
		const history = request.history ?? [];
		let remaining = Math.min(request.historyChars ?? EMBEDDED_LIMITS.defaultHistoryChars,
			EMBEDDED_LIMITS.maxMessageChars - request.message.length);
		let omittedTurns = history.length;
		while (omittedTurns > 0) {
			const turn = history[omittedTurns - 1]!;
			remaining -= turn.user.length + turn.assistant.length;
			if (remaining < 0) break;
			omittedTurns--;
		}
		const provider = {
			...request.provider,
			...(options.apiKey ? { apiKey: options.apiKey } : {}),
		};
		if (request.thinkingLevel !== undefined) validateCustomThinkingLevel(provider, request.thinkingLevel);
		const providerModel = customProviderModelSpec(provider);
		const hostPack = createHostToolPack(request.tools, bridge);
		const artifactsDir = path.join(options.dataDir, "artifacts");
		mkdirSync(artifactsDir, { recursive: true });

		const subagentsEnabled = !chat && (request.subagents ?? true);
		const enabledToolPacks = chat ? [] : [
			...BUILT_IN_PACKS_BASE,
			...(subagentsEnabled ? ["subagents"] : []),
			...(request.tools.length > 0 ? [HOST_TOOL_PACK_NAME] : []),
		];
		const profileRegistry = new AgentProfileRegistry(
			DEFAULT_AGENT_PROFILES
				.filter((profile) => profile.name === "researcher" || profile.name === "reviewer")
				.map((profile) => ({ ...profile, allowedToolPacks: enabledToolPacks, allowedMcpServers: [] })),
		);
		const { config: configOverride, ...overrides } = options.bootstrap ?? {};
		runtime = await bootstrapHarness({
			customProvider: provider,
			extraToolPacks: [hostPack],
			staticSystemPrompt: chat
				? "Answer the current user directly. Use earlier turns for context. No tools are available."
				: EMBEDDED_STATIC_SYSTEM_PROMPT,
			...(chat ? { applyActiveImprovements: false, embeddedChat: { history: history.slice(omittedTurns) } } : {}),
			exposeFailureDetail: true,
			allowBackgroundSubagents: false,
			profileRegistry,
			// Exclude hostile or noisy background machinery: one short-lived run owns this process.
			improvements: false,
			sleepCycleScheduler: false,
			retention: false,
			autoResume: false,
			registerRealProviders: false,
			security: {
				readOnlyTools: request.tools.filter((tool) => tool.readOnly).map((tool) => tool.name),
				taskScopedIdempotencyTools: request.tools.map((tool) => tool.name),
			},
			config: {
				mainModel: providerModel,
				fastModel: providerModel,
				advisorModel: undefined,
				subagentReadOnlyModel: undefined,
				useMockModels: false,
				piDbPath: ":memory:",
				appDbPath: ":memory:",
				artifactsDir,
				skillsDir: chat ? path.join(options.dataDir, "empty-skills") : options.skillsDir,
				codemodeEnabled: false,
				verifierEnabled: false,
				personalToolsEnabled: false,
				devopsAutoApprovalPolicy: false,
				mcpServers: [],
				dokployUrl: undefined,
				dokployApiKey: undefined,
				githubToken: undefined,
				vpsSshHost: undefined,
				sleepCycleSchedulerEnabled: false,
				retentionEnabled: false,
				subagentsEnabled,
				logLevel: "warn",
				...(request.maxTurns ? { defaultMaxTurns: request.maxTurns } : {}),
				...(request.modelTimeoutMs !== undefined ? { modelTimeoutMs: request.modelTimeoutMs } : {}),
				...(request.modelMaxRetries !== undefined ? { modelMaxRetries: request.modelMaxRetries } : {}),
				...configOverride,
			},
			...overrides,
		});

		const { harness } = runtime;
		const model = runtime.config.mainModel;
		const conversation = await harness.createConversation({
			tenant: { ...TENANT, permissions: [...TENANT.permissions] },
			model,
			...(request.thinkingLevel !== undefined ? { thinkingLevel: request.thinkingLevel } : {}),
			...(request.instructions ? { instructions: request.instructions } : {}),
			enabledToolPacks,
			allowedMcpServers: [],
			...(request.maxTurns ? { maxTurns: request.maxTurns } : {}),
		});
		abortHandler = () => {
			bridge.close("The run was cancelled.");
			void harness.abortConversation(conversation.conversationId).catch(() => undefined);
		};
		if (abort.signal.aborted) abortHandler();

		const forwarder = new EventForwarder(write, new Set(request.tools.map((tool) => tool.name)));
		let watching: () => void = () => undefined;
		const attached = new Promise<void>((resolve) => {
			watching = resolve;
		});
		const watcher = (async () => {
			try {
				for await (const event of harness.watchConversation(conversation.conversationId, abort.signal)) {
					watching();
					forwarder.handle(event);
				}
			} catch {
				// A closed or aborted stream is the normal end of watching.
			} finally {
				watching();
			}
		})();
		// Subscribe before the first request so no streamed text is missed (the first event is the snapshot).
		await Promise.race([attached, new Promise<void>((resolve) => setTimeout(resolve, 2_000).unref())]);

		// An abort (or a vanished host) that arrived during startup must not spend a single model call.
		if (abort.signal.aborted || inputClosed) {
			await watcher;
			if (protocolError) throw new Error(protocolError);
			write({ type: "done", status: "unanswered", answer: "", reason: "aborted" });
			return 0;
		}

		const settled = await harness.submitAndWait({
			conversationId: conversation.conversationId,
			content: request.message,
			requestId: request.runId,
		});
		// Let the watcher drain any already-committed final assistant entry / tool updates before aborting the stream,
		// because aborting `watchConversation` discards queued events.
		const targetEntryId = settled.answerEntryId;
		if (!abort.signal.aborted && !inputClosed) {
			const settledObserved = (): boolean =>
				targetEntryId !== undefined ? forwarder.hasEntry(targetEntryId) : forwarder.isIdle();
			if (!settledObserved()) {
				await new Promise<void>((resolve) => {
					const timer = setTimeout(() => {
						forwarder.setUpdateListener(undefined);
						resolve();
					}, 500);
					timer.unref();
					forwarder.setUpdateListener(() => {
						if (settledObserved()) {
							clearTimeout(timer);
							forwarder.setUpdateListener(undefined);
							resolve();
						}
					});
				});
			}
		}
		abort.abort();
		await watcher;
		forwarder.flushOpenTools();
		const usage = totalUsage(await harness.getUsage());
		if (protocolError) throw new Error(protocolError);
		write({ type: "usage", ...usage, ...(request.history ? { omittedTurns } : {}) });
		const cancelled = inputClosed || (settled.status === "unanswered" && settled.reason === "aborted");
		write({
			type: "done",
			status: settled.status === "done" && !cancelled ? "done" : "unanswered",
			answer: settled.answerText ?? "",
			...(settled.reason ? { reason: settled.reason } : cancelled ? { reason: "aborted" } : {}),
			...(typeof settled.detail === "string" ? { detail: settled.detail } : {}),
		});
		return 0;
	} catch (error) {
		const rawMessage = protocolError ?? (error instanceof Error ? error.message : "The harness failed to start.");
		write({ type: "error", message: redactConfiguredApiKey(rawMessage, options.apiKey) });
		return 1;
	} finally {
		bridge.close("The run ended.");
		await runtime?.close().catch(() => undefined);
		abort.abort();
		void reader.catch(() => undefined);
	}
}
