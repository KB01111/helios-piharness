import { afterEach, expect, it, vi } from "vitest";
import { createFreefall, freefallTools } from "../src/embedded/freefall.js";
import { createHostToolPack } from "../src/embedded/host-tools.js";

const token = "a".repeat(32);
const signal = new AbortController().signal;
it("aborts pending approval before network access", async () => {
	const controller = new AbortController();
	const pending = createFreefall(token)("freefall_tasks", {}, () => new Promise(() => {}), controller.signal);
	controller.abort();
	await expect(pending).rejects.toMatchObject({ name: "AbortError" });
});

it("redacts escaped credentials before measuring structured results", async () => {
	const secret = token + '"\\';
	vi.stubGlobal("fetch", async () => Response.json({ result: { structuredContent: { value: secret.repeat(260) } } }));
	const reply = await createFreefall(secret)("freefall_tasks", {}, async () => true, signal);
	expect(reply.result).not.toContain(token);
	expect(reply.truncated).toBe(false);
});
afterEach(() => { vi.unstubAllGlobals(); });

it("registers only task-level tools and fails closed before contacting Freefall", async () => {
	expect(() => createHostToolPack(freefallTools, { call: vi.fn() })).not.toThrow();
	expect(() => createFreefall("short")).toThrow();
	const fetch = vi.fn();
	vi.stubGlobal("fetch", fetch);
	const call = createFreefall(token);
	const deny = vi.fn(async () => false);
	for (const [name, args] of [
		["freefall_act", {}], ["freefall_run_task", { text: "go", mode: "drive" }],
		["freefall_task_status", { id: "1" }], ["freefall_stop", { extra: true }],
	] as const) expect(await call(name, args, deny, signal)).toHaveProperty("error");
	expect(deny).not.toHaveBeenCalled();
	expect(await call("freefall_run_task", { text: "Inspect window" }, deny, signal)).toHaveProperty("error");
	expect(deny).toHaveBeenCalledWith("Inspect window");
	expect(fetch).not.toHaveBeenCalled();
});

it("uses authenticated loopback MCP and returns bounded text without credentials", async () => {
	const methods: string[] = [];
	vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
		expect(url).toBe("http://127.0.0.1:8766/mcp");
		expect(init.redirect).toBe("error");
		expect(new Headers(init.headers).get("authorization")).toBe("Bearer " + token);
		const { id, method, params } = JSON.parse(String(init.body));
		methods.push(method);
		if (method === "tools/call") expect(params).toEqual({ name: "freefall_task_status", arguments: { id: 12 } });
		const result = { content: [{ type: "text", text: token + "x".repeat(9000) }] };
		return new Response("data: " + JSON.stringify({ jsonrpc: "2.0", id, result }) + "\n\n", {
			headers: { "content-type": "text/event-stream" },
		});
	});
	const reply = await createFreefall(token)("freefall_task_status", { id: 12 }, async () => true, signal);
	expect(methods).toEqual(["initialize", "tools/call"]);
	expect(reply.result).toHaveLength(8000);
	expect(reply.result).not.toContain(token);
	expect(reply.truncated).toBe(true);
});
