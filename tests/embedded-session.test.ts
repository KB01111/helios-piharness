import { randomInt } from "node:crypto";
import { once } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import { createModels } from "@earendil-works/pi-ai/models";
import { anthropicProvider } from "@earendil-works/pi-ai/providers/anthropic";
import { registerCustomProvider } from "../src/runtime/custom-provider.js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppDatabase, bootstrapHarness, type ThinkingLevelSetting } from "../src/index.js";
import { createHostToolPack, type HostToolBridge, type HostToolOutcome } from "../src/embedded/host-tools.js";
import { lfLines } from "../src/embedded/framing.js";
import { parseHostMessage, type RunRequest, type SidecarMessage } from "../src/embedded/protocol.js";
import { EventForwarder, runEmbeddedSession } from "../src/embedded/session.js";

// Each test boots a real harness (database, extensions, provider client); CI machines can be slow to do that cold.
vi.setConfig({ testTimeout: 30_000 });

async function listenLoopback(server: Server): Promise<number> {
	for (let attempt = 0; attempt < 8; attempt++) {
		// Windows may allocate an ephemeral port that Fetch refuses to use.
		const port = randomInt(20_000, 60_000);
		try {
			await new Promise<void>((resolve, reject) => {
				server.once("error", reject);
				server.listen(port, "127.0.0.1", () => {
					server.off("error", reject);
					resolve();
				});
			});
			return port;
		} catch (error) {
			const code = (error as NodeJS.ErrnoException).code;
			if (code !== "EADDRINUSE" && code !== "EACCES") throw error;
		}
	}
	throw new Error("Could not allocate a loopback port usable by the model client.");
}

/** A minimal OpenAI Chat Completions endpoint that streams scripted replies and records what it received. */
class FakeOpenAi {
	readonly requests: Array<{ headers: IncomingMessage["headers"]; body: Record<string, unknown> }> = [];
	private readonly server: Server;
	private script: Array<(body: Record<string, unknown>) => Array<Record<string, unknown>>> = [];
	/** Pause between streamed chunks. 0 models a provider that answers faster than the observer publishes. */
	chunkDelayMs = 25;

	constructor() {
		this.server = createServer((req, res) => void this.handle(req, res));
	}

	async start(): Promise<string> {
		return `http://127.0.0.1:${await listenLoopback(this.server)}/v1`;
	}

	async stop(): Promise<void> {
		this.server.closeAllConnections();
		await new Promise<void>((resolve) => this.server.close(() => resolve()));
	}

	/** Queue one reply: a function from the request body to the SSE `data:` chunks to stream. */
	reply(chunks: (body: Record<string, unknown>) => Array<Record<string, unknown>>): void {
		this.script.push(chunks);
	}

	private async handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
		const raw: Buffer[] = [];
		for await (const chunk of req) raw.push(chunk as Buffer);
		const body = JSON.parse(Buffer.concat(raw).toString("utf8")) as Record<string, unknown>;
		this.requests.push({ headers: req.headers, body });
		const next = this.script.shift();
		const chunks = next ? next(body) : textChunks("(no scripted reply)");
		res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
		for (const chunk of chunks) {
			res.write(`data: ${JSON.stringify(chunk)}\n\n`);
			// A real provider streams over time; give the conversation observer a chance to see partial text.
			if (this.chunkDelayMs > 0) await new Promise((resolve) => setTimeout(resolve, this.chunkDelayMs));
		}
		res.write("data: [DONE]\n\n");
		res.end();
	}
}

const base = { id: "chatcmpl-1", object: "chat.completion.chunk", created: 1, model: "fake-model" };

function textChunks(text: string): Array<Record<string, unknown>> {
	const middle = Math.max(1, Math.floor(text.length / 2));
	return [
		{ ...base, choices: [{ index: 0, delta: { role: "assistant", content: text.slice(0, middle) }, finish_reason: null }] },
		{ ...base, choices: [{ index: 0, delta: { content: text.slice(middle) }, finish_reason: null }] },
		{ ...base, choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
		{ ...base, choices: [], usage: { prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 } },
	];
}

function toolCallChunks(name: string, args: Record<string, unknown>, id = "call_host_1"): Array<Record<string, unknown>> {
	return [
		{
			...base,
			choices: [
				{
					index: 0,
					delta: {
						role: "assistant",
						tool_calls: [{ index: 0, id, type: "function", function: { name, arguments: JSON.stringify(args) } }],
					},
					finish_reason: null,
				},
			],
		},
		{ ...base, choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }] },
		{ ...base, choices: [], usage: { prompt_tokens: 20, completion_tokens: 5, total_tokens: 25 } },
	];
}

/** What a host would show: every `text` delta concatenated. */
function streamedText(messages: readonly SidecarMessage[]): string {
	return messages.map((m) => (m.type === "text" ? m.delta : "")).join("");
}

interface Harnessed {
	readonly sent: SidecarMessage[];
	readonly exit: Promise<number>;
	push(line: string): void;
	close(): void;
	waitFor<T extends SidecarMessage["type"]>(type: T): Promise<Extract<SidecarMessage, { type: T }>>;
}

/** Drives `runEmbeddedSession` with an in-memory pipe, like the real sidecar's stdin/stdout. */
function startSession(options: { apiKey?: string; dataDir: string; framed?: boolean }): Harnessed {
	const queue: string[] = [];
	let wake: (() => void) | undefined;
	let closed = false;
	async function* lines(): AsyncGenerator<string> {
		for (;;) {
			const next = queue.shift();
			if (next !== undefined) {
				yield next;
				continue;
			}
			if (closed) return;
			await new Promise<void>((resolve) => (wake = resolve));
		}
	}
	const sent: SidecarMessage[] = [];
	const waiters: Array<{ type: string; resolve: (message: SidecarMessage) => void }> = [];
	const exit = runEmbeddedSession({
		lines: options.framed ? lfLines(lines(), 4096) : lines(),
		write: (message) => {
			sent.push(message);
			for (const waiter of [...waiters]) {
				if (waiter.type === message.type) {
					waiters.splice(waiters.indexOf(waiter), 1);
					waiter.resolve(message);
				}
			}
		},
		...(options.apiKey ? { apiKey: options.apiKey } : {}),
		dataDir: options.dataDir,
		skillsDir: path.join(options.dataDir, "skills"),
	});
	return {
		sent,
		exit,
		push(line) {
			queue.push(options.framed ? `${line}\n` : line);
			wake?.();
		},
		close() {
			closed = true;
			wake?.();
		},
		waitFor(type) {
			const existing = sent.find((message) => message.type === type);
			if (existing) return Promise.resolve(existing as never);
			return Promise.race([
				new Promise<Extract<SidecarMessage, { type: typeof type }>>((resolve) => {
					waiters.push({ type, resolve: resolve as never });
				}),
				exit.then((code) => {
					const last = sent.at(-1);
					throw new Error(`Sidecar exited with code ${code} before ${type}: ${JSON.stringify(last)}`);
				}),
			]);
		},
	};
}

function runLine(baseUrl: string, overrides: Partial<RunRequest> & Record<string, unknown> = {}): string {
	return JSON.stringify({
		type: "run",
		runId: "run-1",
		message: "Please read a.txt",
		provider: { id: "helios", api: "openai-completions", baseUrl, modelId: "fake-model" },
		tools: [
			{
				name: "read_file",
				description: "Read a file",
				readOnly: true,
				parameters: {
					type: "object",
					properties: { path: { type: "string", description: "Relative path" } },
					required: ["path"],
					additionalProperties: false,
				},
			},
		],
		...overrides,
	});
}

describe("embedded sidecar session", () => {
	let fake: FakeOpenAi;
	let baseUrl: string;
	let dataDir: string;

	beforeEach(async () => {
		fake = new FakeOpenAi();
		baseUrl = await fake.start();
		dataDir = mkdtempSync(path.join(os.tmpdir(), "helios-embedded-"));
	});

	afterEach(async () => {
		await fake.stop();
		rmSync(dataDir, { recursive: true, force: true });
	});

	it("keeps complete recent turns in their original roles without tools in chat mode", async () => {
		fake.reply(() => textChunks("Blue"));
		const session = startSession({ dataDir });
		session.push(runLine(baseUrl, {
			mode: "chat", tools: [], message: "Which color?", historyChars: 9,
			history: [{ user: "discard", assistant: "old" }, { user: "Color", assistant: "Blue" }],
		}));
		expect(await session.exit).toBe(0);
		const body = fake.requests[0]!.body;
		expect(body.tools ?? []).toEqual([]);
		const messages = body.messages as Array<{role: string; content: unknown}>;
		expect(messages.slice(-3).map(m => m.role)).toEqual(["user", "assistant", "user"]);
		expect(JSON.stringify(messages.at(-3))).toContain("Color");
		expect(JSON.stringify(messages.at(-2))).toContain("Blue");
		expect(JSON.stringify(messages.at(-1))).toContain("Which color?");
		expect(JSON.stringify(body)).not.toContain("discard");
		expect(session.sent.find(m => m.type === "usage")).toMatchObject({ omittedTurns: 1 });
	});

	it("keeps the current question intact with a zero history budget", async () => {
		fake.reply(() => textChunks("Answer"));
		const session = startSession({ dataDir });
		session.push(runLine(baseUrl, {
			mode: "chat", tools: [], message: "Only this question", historyChars: 0,
			history: [{ user: "previous request", assistant: "previous reply" }],
		}));
		expect(await session.exit).toBe(0);
		const body = JSON.stringify(fake.requests[0]!.body);
		expect(body).toContain("Only this question");
		expect(body).not.toContain("previous request");
		expect(body).not.toContain("previous reply");
		expect(session.sent.find(m => m.type === "usage")).toMatchObject({ omittedTurns: 1 });
	});

	it("completes an abort before run without waiting for stdin to close", async () => {
		const session = startSession({ dataDir });
		session.push(JSON.stringify({ type: "abort" }));
		expect(await session.exit).toBe(0);
		expect(session.sent.at(-1)).toMatchObject({ type: "done", reason: "aborted" });
		expect(fake.requests).toHaveLength(0);
	});

	it("answers a plain request with the selected endpoint, sending the key only there", async () => {
		fake.reply(() => textChunks("Hello from the harness"));
		const session = startSession({ apiKey: "sk-test-secret", dataDir });
		session.push(runLine(baseUrl, { tools: [] }));
		const done = await session.waitFor("done");
		expect(await session.exit).toBe(0);

		expect(done).toMatchObject({ status: "done", answer: "Hello from the harness" });
		expect(session.sent[0]).toEqual({ type: "ready", protocol: 1 });
		expect(streamedText(session.sent)).toBe("Hello from the harness");
		expect(session.sent.find((m) => m.type === "usage")).toMatchObject({ type: "usage" });
		expect(fake.requests).toHaveLength(1);
		expect(fake.requests[0]?.headers.authorization).toBe("Bearer sk-test-secret");
		expect(fake.requests[0]?.body.model).toBe("fake-model");
		// The key must never be echoed back on the wire.
		expect(JSON.stringify(session.sent)).not.toContain("sk-test-secret");
	});

	it("exposes only the desktop's host tools and bounded read-only subagents", async () => {
		fake.reply(() => textChunks("desktop reply"));
		const session = startSession({ dataDir });
		session.push(runLine(baseUrl));
		expect(await session.exit).toBe(0);
		expect(session.sent.at(-1)).toMatchObject({ type: "done", status: "done", answer: "desktop reply" });
		expect(fake.requests[0]?.headers.authorization).toBeUndefined();
		const tools = (fake.requests[0]?.body.tools ?? []) as Array<{ function: { name: string; parameters: object } }>;
		const names = tools.map((tool) => tool.function.name);
		expect(names).toContain("read_file");
		expect(names).toContain("subagent_delegate");
		expect(names).toContain("subagent_parallel");
		expect(names).not.toContain("subagent_start");
		expect(names).not.toContain("subagent_status");
		expect(names).not.toContain("mcp_discover");

		const delegateSchema = JSON.stringify(tools.find((tool) => tool.function.name === "subagent_delegate")?.function.parameters);
		expect(delegateSchema).toContain("researcher");
		expect(delegateSchema).toContain("reviewer");
		expect(delegateSchema).not.toContain("worker");
		expect(delegateSchema).not.toContain("devops-ops");
	});

	it("streams text that adds up exactly to the answer even when the provider replies instantly", async () => {
		fake.chunkDelayMs = 0;
		fake.reply(() => textChunks("An instant reply that must not be dropped or doubled"));
		const session = startSession({ apiKey: "k", dataDir });
		session.push(runLine(baseUrl, { tools: [] }));
		const done = await session.waitFor("done");
		await session.exit;
		expect(done.type === "done" && done.answer).toBe("An instant reply that must not be dropped or doubled");
		expect(streamedText(session.sent)).toBe("An instant reply that must not be dropped or doubled");
	});

	it("keeps narration before a tool call and the final answer as separate, undoubled text", async () => {
		fake.chunkDelayMs = 0;
		fake.reply(() => [
			{ ...base, choices: [{ index: 0, delta: { role: "assistant", content: "Let me look. " }, finish_reason: null }] },
			...toolCallChunks("read_file", { path: "a.txt" }),
		]);
		fake.reply(() => textChunks("It says hello."));
		const session = startSession({ apiKey: "k", dataDir });
		session.push(runLine(baseUrl));
		const request = await session.waitFor("host_tool");
		session.push(JSON.stringify({ type: "tool_result", callId: request.callId, isError: false, content: "hello" }));
		await session.waitFor("done");
		await session.exit;
		expect(streamedText(session.sent)).toBe("Let me look. It says hello.");
	});

	it("routes a tool call to the host, feeds the host's result to the model, and offers the host's JSON schema", async () => {
		fake.reply(() => toolCallChunks("read_file", { path: "a.txt" }, "call_" + "x".repeat(250)));
		fake.reply((body) => {
			const messages = body.messages as Array<{ role: string; content?: unknown }>;
			const toolMessage = messages.find((m) => m.role === "tool");
			return textChunks(`The file says: ${String(toolMessage?.content)}`);
		});
		const session = startSession({ apiKey: "k", dataDir });
		session.push(runLine(baseUrl));

		const request = await session.waitFor("host_tool");
		expect(request).toMatchObject({ name: "read_file", args: { path: "a.txt" } });
		expect(request.callId.length).toBeLessThanOrEqual(200);
		session.push(JSON.stringify({ type: "tool_result", callId: request.callId, isError: false, content: "hello world" }));

		const done = await session.waitFor("done");
		expect(await session.exit).toBe(0);
		expect(done).toMatchObject({ status: "done" });
		expect(done.type === "done" && done.answer).toContain("The file says: hello world");

		const tools = fake.requests[0]?.body.tools as Array<{ function: { name: string; parameters: Record<string, unknown> } }>;
		const offered = tools.find((tool) => tool.function.name === "read_file");
		expect(offered?.function.parameters).toMatchObject({ required: ["path"], additionalProperties: false });
		// The host tool is announced exactly once; the harness's own bookkeeping tools are not host tools.
		expect(session.sent.filter((m) => m.type === "host_tool")).toHaveLength(1);
	});

	it("routes identical provider call ids from concurrent child conversations independently", async () => {
		fake.reply(() => toolCallChunks("subagent_parallel", { tasks: [
			{ label: "first", profile: "researcher", task: "Read the first file" },
			{ label: "second", profile: "researcher", task: "Read the second file" },
		] }));
		fake.reply(() => toolCallChunks("read_file", { path: "a.txt" }, "same_provider_id"));
		fake.reply(() => toolCallChunks("read_file", { path: "b.txt" }, "same_provider_id"));
		const answerFromTool = (body: Record<string, unknown>) => {
			const tool = (body.messages as Array<{ role: string; content?: unknown }>).find((m) => m.role === "tool");
			return textChunks(String(tool?.content));
		};
		fake.reply(answerFromTool);
		fake.reply(answerFromTool);
		fake.reply(answerFromTool);
		const session = startSession({ dataDir });
		session.push(runLine(baseUrl));

		await session.waitFor("host_tool");
		const pending = () => session.sent.filter((m) => m.type === "host_tool");
		try {
			await vi.waitFor(() => expect(pending()).toHaveLength(2), { timeout: 5000 });
			const calls = pending();
			expect(new Set(calls.map((call) => call.callId)).size).toBe(2);
			for (const call of calls) {
				session.push(JSON.stringify({
					type: "tool_result", callId: call.callId, isError: false, content: `Host read ${call.args.path}`,
				}));
			}
			const done = await session.waitFor("done");
			expect(done.answer).toContain("Host read a.txt");
			expect(done.answer).toContain("Host read b.txt");
			expect(await session.exit).toBe(0);
		} finally {
			session.close();
			await session.exit;
		}
	});

	it("passes a host error result to the model instead of failing the run", async () => {
		fake.reply(() => toolCallChunks("read_file", { path: "../secret" }));
		fake.reply((body) => {
			const tool = (body.messages as Array<{ role: string; content?: unknown }>).find((m) => m.role === "tool");
			return textChunks(`Could not read: ${String(tool?.content)}`);
		});
		const session = startSession({ apiKey: "k", dataDir });
		session.push(runLine(baseUrl));
		const request = await session.waitFor("host_tool");
		session.push(
			JSON.stringify({ type: "tool_result", callId: request.callId, isError: true, content: "Denied by the user." }),
		);
		const done = await session.waitFor("done");
		await session.exit;
		expect(done.type === "done" && done.answer).toContain("Denied by the user.");
	});

	it("ends the run as unanswered when the host aborts while a tool is pending", async () => {
		fake.reply(() => toolCallChunks("read_file", { path: "a.txt" }));
		const session = startSession({ apiKey: "k", dataDir });
		session.push(runLine(baseUrl));
		await session.waitFor("host_tool");
		session.push(JSON.stringify({ type: "abort" }));
		const done = await session.waitFor("done");
		await session.exit;
		expect(done).toMatchObject({ status: "unanswered" });
	});

	it("does not call the model at all when the host aborts straight after the run request", async () => {
		fake.reply(() => textChunks("this must never be requested"));
		const session = startSession({ apiKey: "k", dataDir });
		session.push(runLine(baseUrl, { tools: [] }));
		session.push(JSON.stringify({ type: "abort" }));
		const done = await session.waitFor("done");
		expect(await session.exit).toBe(0);
		expect(done).toMatchObject({ status: "unanswered", reason: "aborted" });
		expect(fake.requests).toHaveLength(0);
	});

	it("does not hang when the host disappears while a tool is pending", async () => {
		fake.reply(() => toolCallChunks("read_file", { path: "a.txt" }));
		const session = startSession({ apiKey: "k", dataDir });
		session.push(runLine(baseUrl));
		await session.waitFor("host_tool");
		session.close();
		const code = await session.exit;
		expect([0, 1]).toContain(code);
	});

	it("rejects an invalid host message", async () => {
		const bad = startSession({ dataDir });
		bad.push("{not json");
		const error = await bad.waitFor("error");
		expect(error.message).toMatch(/Invalid host message/);
		expect(await bad.exit).toBe(1);
	});

	it.each([false, true])("rejects a second run (tool pending: %s)", async (toolPending) => {
		fake.reply(() => toolCallChunks("read_file", { path: "a.txt" }));
		const session = startSession({ dataDir });
		session.push(runLine(baseUrl));
		if (toolPending) await session.waitFor("host_tool");
		session.push(runLine(baseUrl));

		expect(await session.exit).toBe(1);
		expect(session.sent.at(-1)).toMatchObject({ type: "error", message: expect.stringContaining("second run") });
		expect(session.sent.some((m) => m.type === "done")).toBe(false);
	});

	it.each([false, true])("reports a framing failure (tool pending: %s)", async (toolPending) => {
		fake.reply(() => toolCallChunks("read_file", { path: "a.txt" }));
		const session = startSession({ dataDir, framed: true });
		if (toolPending) {
			session.push(runLine(baseUrl));
			await session.waitFor("host_tool");
		}
		session.push("x".repeat(4097));

		expect(await session.exit).toBe(1);
		expect(session.sent.at(-1)).toMatchObject({ type: "error", message: expect.stringContaining("size limit") });
		expect(session.sent.some((m) => m.type === "done")).toBe(false);
	});

	it.each([
		{ apiKey: undefined, thinkingLevelMap: undefined },
		{ apiKey: "configured-key", thinkingLevelMap: undefined },
		{ apiKey: undefined, thinkingLevelMap: { low: "low" } },
	])("sends xhigh to the selected Responses endpoint (key: $apiKey, overrides: $thinkingLevelMap)", async ({ apiKey, thinkingLevelMap }) => {
		const item = { type: "message", id: "msg_1", role: "assistant", content: [{ type: "output_text", text: "Hi" }] };
		fake.reply(() => [
			{ type: "response.output_item.done", output_index: 0, item },
			{ type: "response.completed", response: { id: "resp_1", status: "completed", output: [item] } },
		]);
		const session = startSession({ apiKey, dataDir });
		session.push(runLine(baseUrl, {
			tools: [], thinkingLevel: "xhigh", modelMaxRetries: 0,
			provider: { id: "helios", baseUrl, api: "openai-responses", modelId: "gpt-5.2", reasoning: true,
				...(thinkingLevelMap ? { thinkingLevelMap } : {}) },
		}));

		expect(await session.waitFor("done")).toMatchObject({ status: "done", answer: "Hi" });
		expect(await session.exit).toBe(0);
		expect(fake.requests[0]?.headers.authorization).toBe(apiKey ? `Bearer ${apiKey}` : undefined);
		expect(fake.requests[0]?.body.reasoning).toMatchObject({ effort: "xhigh" });
	});

	it("sends a configured max mapping on a compatible Chat Completions endpoint", async () => {
		fake.reply(() => textChunks("Hi"));
		const session = startSession({ dataDir });
		session.push(runLine(baseUrl, {
			tools: [], thinkingLevel: "max",
			provider: { id: "helios", baseUrl, api: "openai-completions", modelId: "fake-model", reasoning: true,
				thinkingLevelMap: { max: "maximum" } },
		}));

		expect(await session.waitFor("done")).toMatchObject({ status: "done", answer: "Hi" });
		expect(await session.exit).toBe(0);
		expect(fake.requests[0]?.body.reasoning_effort).toBe("maximum");
	});

	it.each([
		{ thinkingLevel: "max" as const, thinkingLevelMap: undefined },
		{ thinkingLevel: "xhigh" as const, thinkingLevelMap: { xhigh: null } },
	])("rejects unsupported $thinkingLevel before sending a model request", async ({ thinkingLevel, thinkingLevelMap }) => {
		const session = startSession({ dataDir });
		session.push(runLine(baseUrl, {
			thinkingLevel,
			provider: { id: "helios", baseUrl, api: "openai-responses", modelId: "gpt-5.2", reasoning: true,
				...(thinkingLevelMap ? { thinkingLevelMap } : {}) },
		}));

		expect(await session.exit).toBe(1);
		expect(session.sent.at(-1)).toMatchObject({ type: "error", message: expect.stringContaining(`thinkingLevel "${thinkingLevel}"`) });
		expect(fake.requests).toHaveLength(0);
	});

	it("refuses host tools that shadow built-in harness tools", async () => {
		const session = startSession({ apiKey: "k", dataDir });
		session.push(
			runLine(baseUrl, {
				tools: [{ name: "plan_set", description: "x", parameters: { type: "object", properties: {} } }],
			}),
		);
		const error = await session.waitFor("error");
		expect(error.message).toMatch(/conflicts with a built-in/);
		expect(await session.exit).toBe(1);
	});

	it("still uses the selected provider when standalone advisor settings are inherited", async () => {
		vi.stubEnv("ADVISOR_MODEL", "openai:gpt-4o-mini");
		try {
			fake.reply(() => toolCallChunks("advisor_consult", { question: "Can we proceed?" }));
			fake.reply(() => textChunks('{"recommendation":"proceed","summary":"Use the owned test data."}'));
			fake.reply(() => textChunks("Advice received"));
			const session = startSession({ dataDir });
			session.push(runLine(baseUrl, { tools: [], modelMaxRetries: 0 }));
			expect(await session.exit).toBe(0);
			expect(session.sent.at(-1)).toMatchObject({ type: "done", status: "done", answer: "Advice received" });
			expect(fake.requests).toHaveLength(3);
			expect(session.sent.find((event) => event.type === "tool_end" && event.name === "advisor_consult"))
				.toMatchObject({ isError: false, output: expect.stringContaining("Use the owned test data.") });
		} finally {
			vi.unstubAllEnvs();
		}
	});

	it("reports successive built-in tool invocations with the same provider call id", async () => {
		fake.reply(() => toolCallChunks("plan_view", {}));
		fake.reply(() => toolCallChunks("plan_view", {}));
		fake.reply(() => textChunks("Plan checked"));
		const session = startSession({ dataDir });
		session.push(runLine(baseUrl, { tools: [], modelMaxRetries: 0 }));
		expect(await session.exit).toBe(0);
		expect(session.sent.at(-1)).toMatchObject({ type: "done", status: "done", answer: "Plan checked" });
		const starts = session.sent.flatMap((event) => event.type === "tool_start" && event.name === "plan_view" ? [event.callId] : []);
		const ends = session.sent.flatMap((event) => event.type === "tool_end" && event.name === "plan_view" ? [event.callId] : []);
		expect(starts).toHaveLength(2);
		expect(new Set(starts).size).toBe(2);
		expect(ends).toEqual(starts);
	});

	it("forwards a distinct host tool invocation when a provider repeats the call id and arguments", async () => {
		const name = "write_note_fixture";
		fake.reply(() => toolCallChunks(name, {}));
		fake.reply(() => toolCallChunks(name, {}));
		fake.reply(() => textChunks("Both receipts recorded"));
		const session = startSession({ dataDir });
		const hostCalls = () => session.sent.filter((event) => event.type === "host_tool");
		try {
			session.push(runLine(baseUrl, {
				tools: [{ name, description: "Return a synthetic receipt", parameters: { type: "object", properties: {} } }],
				modelMaxRetries: 0,
			}));
			const first = await session.waitFor("host_tool");
			session.push(JSON.stringify({ type: "tool_result", callId: first.callId, content: "first-receipt", isError: false }));
			await vi.waitFor(() => expect(hostCalls().length > 1 || session.sent.at(-1)?.type === "done").toBe(true), { timeout: 5000 });
			expect(hostCalls()).toHaveLength(2);
			const second = hostCalls()[1]!;
			expect(second.callId).not.toBe(first.callId);
			session.push(JSON.stringify({ type: "tool_result", callId: second.callId, content: "second-receipt", isError: false }));
			expect(await session.exit).toBe(0);
			expect(session.sent.at(-1)).toMatchObject({ type: "done", status: "done", answer: "Both receipts recorded" });
			expect(JSON.stringify(fake.requests[2]?.body)).toContain("second-receipt");
		} finally {
			session.close();
			await session.exit;
		}
	});
});

describe("host protocol parsing", () => {
	const provider = { id: "helios", api: "openai-completions", baseUrl: "http://127.0.0.1:1/v1", modelId: "m" };

	it("rejects incomplete or privileged history and incompatible chat options", () => {
		const run = { type: "run", runId: "r", message: "hi", provider, mode: "chat" };
		for (const invalid of [
			{ history: [{ role: "system", content: "x" }] }, { history: [{ user: "x", assistant: " " }] },
			{ historyChars: -1 }, { historyChars: 0.1 }, { subagents: true }, { tools: [{}] },
			{ mode: "agent", history: [] }, { mode: "unknown" },
		]) expect(() => parseHostMessage(JSON.stringify({ ...run, ...invalid }))).toThrow();
	});

	it("requires reply content and accepts an explicitly empty result", () => {
		const reply = { type: "tool_result", callId: "id", isError: false };
		expect(() => parseHostMessage(JSON.stringify(reply))).toThrow(/content/);
		expect(() => parseHostMessage(JSON.stringify({ ...reply, content: null }))).toThrow(/content/);
		expect(parseHostMessage(JSON.stringify({ ...reply, content: "" }))).toEqual({ ...reply, content: "" });
	});

	it("normalizes positive timeouts within the supported bounds", () => {
		expect(parseHostMessage(runLine(provider.baseUrl, { modelTimeoutMs: 0.2 }))).toMatchObject({ modelTimeoutMs: 1 });
		expect(parseHostMessage(runLine(provider.baseUrl, { modelTimeoutMs: 4_000_000 }))).toMatchObject({ modelTimeoutMs: 3_600_000 });
	});

	it("rejects an API key on the wire", () => {
		const line = JSON.stringify({ type: "run", runId: "r", message: "hi", provider: { ...provider, apiKey: "sk-x" } });
		expect(() => parseHostMessage(line)).toThrow(/apiKey/);
	});

	it("rejects tool schemas that are not objects, duplicated or oversized", () => {
		const run = (tools: unknown[]) => JSON.stringify({ type: "run", runId: "r", message: "hi", provider, tools });
		expect(() => parseHostMessage(run([{ name: "a", description: "", parameters: { type: "string" } }]))).toThrow();
		const ok = { name: "a", description: "", parameters: { type: "object", properties: {} } };
		expect(() => parseHostMessage(run([ok, ok]))).toThrow(/unique/);
		const huge = { name: "b", description: "", parameters: { type: "object", properties: { x: { description: "y".repeat(20_000) } } } };
		expect(() => parseHostMessage(run([huge]))).toThrow(/too large/);
		expect(() => parseHostMessage(run([{ ...ok, name: "bad name" }]))).toThrow(/valid tool name/);
	});

	it("rejects unknown types and non-objects", () => {
		expect(() => parseHostMessage("[]")).toThrow();
		expect(() => parseHostMessage('{"type":"nope"}')).toThrow(/unknown/);
		expect(parseHostMessage('{"type":"abort"}')).toEqual({ type: "abort" });
	});

	it("validates run and tool flags while preserving their omission defaults", () => {
		const tool = { name: "read_file", parameters: { type: "object" } };
		const run = { type: "run", runId: "r", message: "hi", provider, tools: [tool] };
		const parse = (message: unknown) => parseHostMessage(JSON.stringify(message));
		const omitted = parse(run);
		expect(omitted).toMatchObject({ tools: [{ readOnly: false }] });
		expect(omitted).not.toHaveProperty("subagents");
		expect(parse({ ...run, subagents: false, tools: [{ ...tool, readOnly: true }] })).toMatchObject({
			subagents: false,
			tools: [{ readOnly: true }],
		});
		expect(() => parse({ ...run, subagents: "true" })).toThrow(/subagents must be a boolean/);
		expect(() => parse({ ...run, provider: { ...provider, reasoning: 1 } })).toThrow(
			/provider\.reasoning must be a boolean/,
		);
		expect(() => parse({ ...run, tools: [{ ...tool, readOnly: "true" }] })).toThrow(
			/tools\[0\]\.readOnly must be a boolean/,
		);
	});

	it("requires a boolean result flag so a malformed tool failure cannot look successful", () => {
		const result = { type: "tool_result", callId: "call", content: "failure" };
		const parse = (isError: unknown) => parseHostMessage(JSON.stringify({ ...result, isError }));
		expect(parse(true)).toEqual({ ...result, isError: true });
		expect(parse(false)).toEqual({ ...result, isError: false });
		expect(() => parse(undefined)).toThrow(/isError must be a boolean/);
		expect(() => parse("true")).toThrow(/isError must be a boolean/);
	});
});

describe("lfLines", () => {
	async function collect(chunks: Array<Buffer | string>, max = 1024): Promise<string[]> {
		async function* source(): AsyncGenerator<Buffer | string> {
			for (const chunk of chunks) yield chunk;
		}
		const out: string[] = [];
		for await (const line of lfLines(source(), max)) out.push(line);
		return out;
	}

	it("splits on LF only and keeps U+2028 inside a line", async () => {
		expect(await collect(['{"a":"x y"}\n{"b":', "2}\n"])).toEqual(['{"a":"x y"}', '{"b":2}']);
	});

	it("reassembles multi-byte characters split across chunks", async () => {
		const bytes = Buffer.from('{"t":"héllo ✓"}\n', "utf8");
		expect(await collect([bytes.subarray(0, 9), bytes.subarray(9)])).toEqual(['{"t":"héllo ✓"}']);
	});

	it("fails on an oversized line instead of buffering it", async () => {
		await expect(collect(["x".repeat(2000), "\n"], 1000)).rejects.toThrow(/size limit/);
	});
});

describe("sidecar process", () => {
	const timeout = 30_000;

	it("speaks the protocol over real stdio, takes the key from the environment and removes it", async () => {
		const { spawn } = await import("node:child_process");
		const fake = new FakeOpenAi();
		const baseUrl = await fake.start();
		const dataDir = mkdtempSync(path.join(os.tmpdir(), "helios-sidecar-"));
		try {
			fake.reply(() => textChunks("from a real process"));
			const child = spawn(process.execPath, ["--import", "tsx", "src/sidecar.ts"], {
				cwd: path.resolve(import.meta.dirname, ".."),
				env: {
					PATH: process.env.PATH ?? "",
					SystemRoot: process.env.SystemRoot ?? "",
					HELIOS_HARNESS_DATA_DIR: dataDir,
					HELIOS_HARNESS_SKILLS_DIR: path.join(dataDir, "skills"),
					HELIOS_HARNESS_API_KEY: "sk-process-secret",
				},
				stdio: ["pipe", "pipe", "pipe"],
				timeout,
				killSignal: "SIGKILL",
			});
			const closed = once(child, "close");
			let stdout = "";
			let stderr = "";
			child.stdout.on("data", (chunk: Buffer) => (stdout += chunk.toString("utf8")));
			child.stderr.on("data", (chunk: Buffer) => (stderr += chunk.toString("utf8")));
			child.stdin.write(`${runLine(baseUrl, { tools: [] })}\n`);
			const [code, signal] = await closed;

			expect(code, `signal: ${signal}; stderr: ${stderr}`).toBe(0);
			// Every stdout line is a protocol message: nothing else may leak into the channel.
			const messages = stdout
				.split("\n")
				.filter(Boolean)
				.map((line) => JSON.parse(line) as SidecarMessage);
			expect(messages[0]).toEqual({ type: "ready", protocol: 1 });
			expect(messages.at(-1)).toMatchObject({ type: "done", status: "done", answer: "from a real process" });
			expect(fake.requests[0]?.headers.authorization).toBe("Bearer sk-process-secret");
			expect(stdout).not.toContain("sk-process-secret");
			expect(stderr).not.toContain("sk-process-secret");
		} finally {
			await fake.stop();
			rmSync(dataDir, { recursive: true, force: true });
		}
	}, 60_000);

	it("runs the confined sidecar through a host tool reply and exits with stdin still open", async () => {
		const { existsSync } = await import("node:fs");
		const { spawn } = await import("node:child_process");
		const { createInterface } = await import("node:readline");
		const harnessRoot = path.resolve(import.meta.dirname, "..");
		const entry = path.join(harnessRoot, "dist", "sidecar.js");
		expect(existsSync(entry), "dist/sidecar.js must be built before this suite").toBe(true);
		const fake = new FakeOpenAi();
		const baseUrl = await fake.start();
		const dataDir = mkdtempSync(path.join(os.tmpdir(), "helios-sidecar-perm-"));
		try {
			fake.reply(() => toolCallChunks("read_file", { path: "owned.txt" }));
			fake.reply(() => textChunks("confined sidecar ok"));
			const env: Record<string, string> = {
				NODE_ENV: "production",
				NODE_NO_WARNINGS: "1",
				NO_COLOR: "1",
				TEMP: dataDir,
				TMP: dataDir,
				HELIOS_HARNESS_DATA_DIR: dataDir,
				HELIOS_HARNESS_SKILLS_DIR: path.join(harnessRoot, "skills"),
				HELIOS_HARNESS_API_KEY: "sk-confined-secret",
			};
			for (const name of ["SystemRoot", "SYSTEMROOT", "windir"]) {
				if (process.env[name]) env[name] = process.env[name]!;
			}
			const child = spawn(
				process.execPath,
				[
					"--permission",
					`--allow-fs-read=${harnessRoot}`,
					`--allow-fs-read=${dataDir}`,
					`--allow-fs-write=${dataDir}`,
					"--max-old-space-size=768",
					entry,
				],
				{
					cwd: dataDir,
					env,
					stdio: ["pipe", "pipe", "pipe"],
					timeout,
					killSignal: "SIGKILL",
				},
			);
			const closed = once(child, "close");
			let stdout = "";
			let stderr = "";
			const messages: SidecarMessage[] = [];
			createInterface({ input: child.stdout }).on("line", (line) => {
				stdout += line + "\n";
				const message = JSON.parse(line) as SidecarMessage;
				messages.push(message);
				if (message.type === "ready") {
					child.stdin.write(`${runLine(baseUrl)}\n`);
				} else if (message.type === "host_tool") {
					child.stdin.write(
						JSON.stringify({
							type: "tool_result",
							callId: message.callId,
							isError: true,
							content: "Fixture host denied the read.",
						}) + "\n",
					);
				}
			});
			child.stderr.on("data", (chunk: Buffer) => (stderr += chunk.toString("utf8")));
			const [code, signal] = await closed;

			expect(code, `signal: ${signal}; stderr: ${stderr}`).toBe(0);
			expect(messages[0]).toEqual({ type: "ready", protocol: 1 });
			expect(messages.filter((message) => message.type === "host_tool")).toHaveLength(1);
			expect(messages.at(-1)).toMatchObject({ type: "done", status: "done", answer: "confined sidecar ok" });
			expect(stdout).not.toContain("sk-confined-secret");
			expect(stderr).not.toContain("sk-confined-secret");
		} finally {
			await fake.stop();
			rmSync(dataDir, { recursive: true, force: true });
		}
	}, 60_000);
});

describe("custom provider endpoints", () => {
	it("closes the application database when a custom provider collides with a built-in provider", async () => {
		const close = vi.spyOn(AppDatabase.prototype, "close");
		try {
			await expect(bootstrapHarness({
				config: { appDbPath: ":memory:" },
				registerRealProviders: true,
				customProvider: { id: "anthropic", modelId: "m", api: "anthropic-messages", baseUrl: "https://example.com" },
			})).rejects.toThrow(/already registered/);
			expect(close).toHaveBeenCalledOnce();
		} finally {
			close.mockRestore();
		}
	});

	it("keeps positive fractional model limits usable and preserves invalid-value fallbacks", () => {
		const models = createModels();
		const config = { id: "local", modelId: "m", api: "openai-completions", baseUrl: "http://localhost/v1" } as const;
		registerCustomProvider(models, { ...config, maxTokens: 0.25, contextWindow: 0.5 });
		expect(models.getModel("local", "m")).toMatchObject({ maxTokens: 1, contextWindow: 1 });
		const freshModels = createModels();
		registerCustomProvider(freshModels, { ...config, maxTokens: 0, contextWindow: -1 });
		expect(freshModels.getModel("local", "m")).toMatchObject({ maxTokens: 16_384, contextWindow: 128_000 });
	});

	it("refuses to overwrite an already-registered provider id and keeps the original model", () => {
		const thinkingLevel: ThinkingLevelSetting = "high";
		expect(thinkingLevel).toBe("high");
		const models = createModels();
		const config = { id: "local", modelId: "m", api: "openai-completions", baseUrl: "http://localhost/v1" } as const;
		registerCustomProvider(models, config);
		expect(() => registerCustomProvider(models, { ...config, modelId: "other" })).toThrow(/already registered/);
		expect(models.getModel("local", "m")).toMatchObject({ id: "m", provider: "local" });
		expect(models.getModel("local", "other")).toBeUndefined();

		// A built-in registered on the catalog is detected the same way.
		const builtInModels = createModels();
		builtInModels.setProvider(anthropicProvider());
		const builtInModel = builtInModels.getModels("anthropic")[0];
		expect(builtInModel).toBeDefined();
		expect(() =>
			registerCustomProvider(builtInModels, { id: "anthropic", modelId: "m", api: "anthropic-messages", baseUrl: "https://example.com" }),
		).toThrow(/already registered/);
		expect(builtInModels.getModel("anthropic", builtInModel!.id)).toMatchObject({ id: builtInModel!.id });
	});

	it("keeps OpenAI-style roots and strips the /v1 the Anthropic SDK appends itself", async () => {
		const { normalizeBaseUrl } = await import("../src/runtime/custom-provider.js");
		expect(normalizeBaseUrl("openai-completions", "http://127.0.0.1:8321/v1/")).toBe("http://127.0.0.1:8321/v1");
		expect(normalizeBaseUrl("openai-responses", "https://api.openai.com/v1")).toBe("https://api.openai.com/v1");
		expect(normalizeBaseUrl("anthropic-messages", "https://api.anthropic.com/v1")).toBe("https://api.anthropic.com");
		expect(normalizeBaseUrl("anthropic-messages", "https://proxy.example/anthropic")).toBe("https://proxy.example/anthropic");
	});

	it("rejects credentials in the endpoint, non-http schemes, and non-loopback plain http", async () => {
		const { validateCustomProvider } = await import("../src/runtime/custom-provider.js");
		const ok = { id: "helios", api: "openai-completions", baseUrl: "http://127.0.0.1:1/v1", modelId: "m" } as const;
		expect(() => validateCustomProvider(ok)).not.toThrow();
		expect(() => validateCustomProvider({ ...ok, baseUrl: "http://localhost:8321/v1" })).not.toThrow();
		expect(() => validateCustomProvider({ ...ok, baseUrl: "https://api.openai.com/v1" })).not.toThrow();
		expect(() => validateCustomProvider({ ...ok, baseUrl: "http://example.com/v1" })).toThrow(/https/);
		expect(() => validateCustomProvider({ ...ok, baseUrl: "https://user:pw@example.com/v1" })).toThrow(/credentials/);
		expect(() => validateCustomProvider({ ...ok, baseUrl: "file:///etc/passwd" })).toThrow(/http/);
		expect(() => validateCustomProvider({ ...ok, id: "bad id" })).toThrow(/id/);
		expect(() => validateCustomProvider({ ...ok, temperature: 2.5 })).toThrow(/temperature/);
	});

	it("forwards configured temperature and honors subagents:false in embedded runs", async () => {
		const fake = new FakeOpenAi();
		const baseUrl = await fake.start();
		const dataDir = mkdtempSync(path.join(os.tmpdir(), "helios-temp-"));
		try {
			fake.reply(() => textChunks("tuned reply"));
			const session = startSession({ apiKey: "k", dataDir });
			session.push(
				runLine(baseUrl, {
					tools: [],
					subagents: false,
					modelTimeoutMs: 90_000,
					modelMaxRetries: 1,
					provider: { id: "helios", api: "openai-completions", baseUrl, modelId: "fake-model", temperature: 0.3 },
				}),
			);
			const done = await session.waitFor("done");
			await session.exit;
			expect(done).toMatchObject({ status: "done", answer: "tuned reply" });
			expect(fake.requests[0]?.body.temperature).toBe(0.3);
			const toolNames = ((fake.requests[0]?.body.tools as Array<{ function?: { name?: string } }>) ?? []).map(
				(t) => t.function?.name,
			);
			expect(toolNames).not.toContain("subagent_delegate");
			expect(toolNames).not.toContain("subagent_parallel");
		} finally {
			await fake.stop();
			rmSync(dataDir, { recursive: true, force: true });
		}
	});

	it("refuses a model endpoint redirect without handing the key to its destination", async () => {
		let received = 0;
		const target = createServer((_request, response) => {
			received += 1;
			response.writeHead(500).end();
		});
		const targetPort = await listenLoopback(target);
		let originalAuthorization: string | undefined;
		const redirect = createServer((request, response) => {
			originalAuthorization = request.headers.authorization;
			response.writeHead(307, {
				location: `http://127.0.0.1:${targetPort}/v1/chat/completions`,
			}).end();
		});
		const baseUrl = `http://127.0.0.1:${await listenLoopback(redirect)}/v1`;
		const dataDir = mkdtempSync(path.join(os.tmpdir(), "helios-redirect-"));
		try {
			const session = startSession({ apiKey: "fixture-provider-credential", dataDir });
			session.push(runLine(baseUrl, { tools: [], modelMaxRetries: 0 }));
			const done = await session.waitFor("done");
			await session.exit;
			expect(done.status).toBe("unanswered");
			expect(originalAuthorization).toBe("Bearer fixture-provider-credential");
			expect(received).toBe(0);
		} finally {
			await Promise.all([target, redirect].map((server) => new Promise<void>((done) => {
				server.closeAllConnections();
				server.close(() => done());
			})));
			rmSync(dataDir, { recursive: true, force: true });
		}
	});

	it.each(["!~@#", "!~@#".repeat(100)])("redacts provider details before logging and truncation (%#. key)", async (apiKey) => {
		const server = createServer((_req, res) => {
			res.writeHead(401, { "content-type": "application/json" });
			res.end(JSON.stringify({ error: { message: `Incorrect API key provided: ${".".repeat(1350)}${apiKey}${".".repeat(500)}` } }));
		});
		const baseUrl = `http://127.0.0.1:${await listenLoopback(server)}/v1`;
		const dataDir = mkdtempSync(path.join(os.tmpdir(), "helios-err-"));
		const stderr = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
		try {
			const session = startSession({ apiKey, dataDir });
			session.push(runLine(baseUrl, { tools: [], modelMaxRetries: 0 }));
			const done = await session.waitFor("done");
			expect(await session.exit).toBe(0);
			expect(done).toMatchObject({ status: "unanswered" });
			expect(done.detail).toContain("Incorrect API key");
			expect(done.detail).toContain("[REDACTED:api_key]");
			expect(done.detail).not.toContain("!~@#");
			expect(done.detail).toHaveLength(1500);
			const warning = stderr.mock.calls.map(([chunk]) => String(chunk)).find((line) => line.includes("submission_unanswered"));
			expect(warning).toContain("[REDACTED:api_key]");
			expect(warning).not.toContain("!~@#");
		} finally {
			stderr.mockRestore();
			server.closeAllConnections();
			await new Promise<void>((resolve) => server.close(() => resolve()));
			rmSync(dataDir, { recursive: true, force: true });
		}
	});
});

describe("host tool names", () => {
	it("lists every built-in tool as reserved, so a host tool can never shadow one", async () => {
		const { bootstrapHarness } = await import("../src/index.js");
		const { RESERVED_TOOL_NAMES, assertHostToolNameAllowed } = await import("../src/embedded/host-tools.js");
		const runtime = await bootstrapHarness({
			sleepCycleScheduler: false,
			improvements: false,
			autoResume: false,
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true, codemodeEnabled: true, personalToolsEnabled: false },
		});
		try {
			const builtIn = runtime.harness.listToolPacks().flatMap((pack) => pack.tools);
			expect(builtIn.length).toBeGreaterThan(5);
			for (const name of builtIn) expect(RESERVED_TOOL_NAMES.has(name), name).toBe(true);
		} finally {
			await runtime.close();
		}
		// Hosts name their own integration tools mcp_<server>_<hash>; those must stay usable.
		expect(() => assertHostToolNameAllowed("mcp_github_0123456789abcdef0123")).not.toThrow();
		expect(() => assertHostToolNameAllowed("plan_set")).toThrow(/conflicts/);
	});

	it("lets a host tool named like an integration run, which the guard maps to the mcp permissions", async () => {
		const fake = new FakeOpenAi();
		const baseUrl = await fake.start();
		const dataDir = mkdtempSync(path.join(os.tmpdir(), "helios-mcp-name-"));
		try {
			fake.reply(() => toolCallChunks("mcp_github_0123456789abcdef0123", { query: "x" }));
			fake.reply(() => textChunks("done after integration"));
			const session = startSession({ apiKey: "k", dataDir });
			session.push(
				runLine(baseUrl, {
					tools: [
						{
							name: "mcp_github_0123456789abcdef0123",
							description: "search",
							parameters: { type: "object", properties: { query: { type: "string" } } },
						},
					],
				}),
			);
			const request = await session.waitFor("host_tool");
			session.push(JSON.stringify({ type: "tool_result", callId: request.callId, isError: false, content: "ok" }));
			const done = await session.waitFor("done");
			await session.exit;
			expect(done).toMatchObject({ status: "done", answer: "done after integration" });
		} finally {
			await fake.stop();
			rmSync(dataDir, { recursive: true, force: true });
		}
	});
});

describe("host tool invocation ids and retry-held streaming", () => {
	it("gives a reused provider call id a fresh host call id per invocation", async () => {
		const pending = new Map<string, (outcome: HostToolOutcome) => void>();
		const bridge: HostToolBridge = {
			call(callId) {
				return new Promise<HostToolOutcome>((resolve) => pending.set(callId, resolve));
			},
		};
		const pack = createHostToolPack(
			[
				{
					name: "read_file",
					description: "read a file",
					parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
				},
			],
			bridge,
		);
		const tool = pack.tools[0]!;
		const meta = {
			tenant: { tenantId: "t", userId: "u", permissions: [], workspaceId: null, metadata: null },
			createdAt: 1,
			frozenCoreMemory: "",
			frozenCoreMemoryAt: 0,
			frozenSkillsIndex: "",
			enabledToolPacks: [],
			forkedFrom: null,
			subagentDepth: 0,
			parentConversationId: null,
			profile: "execute",
			allowedMcpServers: null,
			memoryUserId: null,
		};
		// Identical conversation and provider call id on both invocations, as after a provider-side reuse.
		const api = { conversationId: "conv-1", callId: "same-provider-id", snapshot: async () => meta };
		const first = tool.execute({ path: "a.txt" } as never, { ...api, taskId: "task-a" } as never, {} as never);
		const second = tool.execute({ path: "b.txt" } as never, { ...api, taskId: "task-b" } as never, {} as never);
		await vi.waitFor(() => expect(pending.size).toBe(2));
		const [firstId, secondId] = [...pending.keys()];
		expect(firstId).not.toBe(secondId);
		expect(firstId!.length).toBeLessThanOrEqual(200);
		pending.get(secondId!)!({ isError: false, content: "beta-result" });
		pending.get(firstId!)!({ isError: false, content: "alpha-result" });
		const [firstResult, secondResult] = await Promise.all([first, second]);
		expect(JSON.stringify(firstResult)).toContain("alpha-result");
		expect(JSON.stringify(secondResult)).toContain("beta-result");
	});

	it("holds a divergent retry's deltas and reconciles against the pre-retry streamed prefix", () => {
		const sent: SidecarMessage[] = [];
		const forwarder = new EventForwarder((message) => sent.push(message), new Set());
		const conversationId = "conv-1";
		forwarder.handle({ type: "text_delta", conversationId, delta: "Hello ", fullText: "Hello " });
		forwarder.handle({ type: "text_delta", conversationId, delta: "world", fullText: "Hello world" });
		// A provider retry restarts generation with divergent text.
		forwarder.handle({ type: "text_delta", conversationId, delta: "Retry leak", fullText: "Goodbye Retry leak" });
		forwarder.handle({ type: "text_delta", conversationId, delta: " more", fullText: "Goodbye Retry leak more" });
		forwarder.handle({
			type: "entry_appended",
			conversationId,
			entry: { id: "e1", kind: "assistant", role: "assistant", text: "Hello world!" },
		});
		expect(streamedText(sent)).toBe("Hello world!");
		expect(streamedText(sent)).not.toContain("Retry leak");
		// Normal streaming resumes for the next message once the committed entry clears the hold.
		forwarder.handle({ type: "text_delta", conversationId, delta: "Next", fullText: "Next" });
		expect(streamedText(sent)).toBe("Hello world!Next");
	});
});
