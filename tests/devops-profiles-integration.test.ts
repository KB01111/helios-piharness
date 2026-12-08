import { createHmac } from "node:crypto";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
	bootstrapHarness,
	createHttpServer,
	DEFAULT_PERMISSIONS,
	type McpTransport,
	type TenantContext,
} from "../src/index.js";

const TENANT: TenantContext = {
	tenantId: "tenant-ops",
	userId: "kevin",
	permissions: [...DEFAULT_PERMISSIONS],
};

function mockJsonResponse(body: unknown, status = 200): Response {
	return new Response(JSON.stringify(body), {
		status,
		headers: { "content-type": "application/json" },
	});
}

describe("Personal + DevOps Profiles End-to-End Integration", () => {
	it("isolates personal vs devops-triage tools, enforces read-only plan mode, and namespaces devops memory", async () => {
		let redeployCalled = false;
		const dokployFetch: typeof fetch = async (input) => {
			const url = String(input);
			if (url.includes("/project.all")) {
				return mockJsonResponse([{ projectId: "proj-1", name: "prod-stack" }]);
			}
			if (url.includes("/application.redeploy")) {
				redeployCalled = true;
				return mockJsonResponse({ ok: true });
			}
			return mockJsonResponse({}, 404);
		};

		const rt = await bootstrapHarness({
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true, skillsDir: path.resolve("skills") },
			sleepCycleScheduler: false,
			dokploy: {
				baseUrl: "https://dokploy.internal/api",
				apiKey: "dp-secret-key",
				fetchImpl: dokployFetch,
			},
			vpsSsh: {
				host: "vps.internal",
				executor: async (cmd) => ({ stdout: `ok:${cmd}`, stderr: "", exitCode: 0 }),
			},
		});

		try {
			// Seed a personal memory and a devops-namespaced memory
			await rt.capabilities.memory.pinMemory(TENANT.tenantId, TENANT.userId, {
				key: "user.hobby",
				content: "Enjoys espresso",
				kind: "preference",
			});
			await rt.capabilities.memory.pinMemory(TENANT.tenantId, `${TENANT.userId}:devops`, {
				key: "infra.vps_region",
				content: "Hetzner Nuremberg EU-Central",
				kind: "fact",
			});

			const personalConv = await rt.harness.createConversation({
				tenant: TENANT,
				profile: "personal",
			});
			expect(personalConv.profile).toBe("personal");
			expect(personalConv.enabledToolPacks).toContain("personal");
			expect(personalConv.enabledToolPacks).not.toContain("dokploy");

			let personalTurn = 0;
			let triageTurn = 0;
			let personalOffered: readonly string[] = [];
			let triageOffered: readonly string[] = [];
			let triageSystemPrompt = "";

			rt.testModel.setDefaultMainHandler((req) => {
				if (req.effectiveSystemPrompt.includes("DEVOPS-TRIAGE")) {
					triageOffered = req.offeredToolNames;
					triageSystemPrompt = req.effectiveSystemPrompt;
					triageTurn += 1;
					if (triageTurn === 1) {
						return {
							type: "tool_calls",
							calls: [
								{ id: "tr_proj", name: "dokploy_list_projects", arguments: {} },
								{ id: "tr_vps", name: "vps_inspect", arguments: { action: "uptime" } },
								{ id: "tr_mem", name: "memory_search", arguments: { query: "Hetzner" } },
								// Must be deterministically blocked in read-only Plan Mode!
								{
									id: "tr_mut",
									name: "dokploy_redeploy",
									arguments: { targetType: "application", targetId: "app-1" },
								},
							],
						};
					}
					return { type: "text", text: "Triage complete: prod-stack healthy on Hetzner Nuremberg." };
				}

				personalOffered = req.offeredToolNames;
				personalTurn += 1;
				if (personalTurn === 1) {
					return {
						type: "tool_calls",
						calls: [
							{
								id: "p_triage",
								name: "subagent_delegate",
								arguments: {
									profile: "devops-triage",
									task: "Check Dokploy projects and VPS uptime",
								},
							},
						],
					};
				}
				return { type: "text", text: "DevOps triage reports prod-stack is healthy." };
			});

			const settled = await rt.harness.submitAndWait({
				conversationId: personalConv.conversationId,
				content: "Check on my Dokploy VPS",
			});

			expect(settled.status).toBe("done");
			expect(settled.answerText).toContain("prod-stack");

			// Extension scoping: personal conversation never sees DevOps tools; triage child sees them!
			expect(personalOffered).toContain("personal_daily_briefing");
			expect(personalOffered).not.toContain("dokploy_list_projects");
			expect(personalOffered).not.toContain("vps_inspect");

			expect(triageOffered).toContain("dokploy_list_projects");
			expect(triageOffered).toContain("vps_inspect");
			expect(triageOffered).not.toContain("personal_daily_briefing");

			// Memory namespace isolation: devops-triage froze devops memory, NOT personal memory!
			expect(triageSystemPrompt).toContain("Hetzner Nuremberg");
			expect(triageSystemPrompt).not.toContain("Enjoys espresso");

			// Read-only enforcement: redeploy was never executed
			expect(redeployCalled).toBe(false);
		} finally {
			await rt.close();
		}
	});

	it("runs background devops-ops via subagent_start, parks on default approval gate, and completes after approval", async () => {
		let redeployCount = 0;
		const dokployFetch: typeof fetch = async (input) => {
			const url = String(input);
			if (url.includes("/application.redeploy")) {
				redeployCount += 1;
				return mockJsonResponse({ status: "queued", deploymentId: "dep-99" });
			}
			return mockJsonResponse({}, 404);
		};

		const rt = await bootstrapHarness({
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true },
			sleepCycleScheduler: false,
			dokploy: {
				baseUrl: "https://dokploy.internal/api",
				apiKey: "dp-secret-key",
				fetchImpl: dokployFetch,
			},
		});

		try {
			const personalConv = await rt.harness.createConversation({
				tenant: TENANT,
				profile: "personal",
			});

			let opsTurn = 0;
			let parentTurn = 0;
			let spawnedChildId = "";

			rt.testModel.setDefaultMainHandler((req) => {
				if (req.effectiveSystemPrompt.includes("DEVOPS-OPS")) {
					opsTurn += 1;
					if (opsTurn === 1) {
						return {
							type: "tool_calls",
							calls: [
								{
									id: "ops_redeploy",
									name: "dokploy_redeploy",
									arguments: { targetType: "application", targetId: "app-42", title: "Hotfix redeploy" },
								},
							],
						};
					}
					return { type: "text", text: "Redeploy queued successfully (dep-99)." };
				}

				parentTurn += 1;
				if (parentTurn === 1) {
					return {
						type: "tool_calls",
						calls: [
							{
								id: "p_start",
								name: "subagent_start",
								arguments: {
									profile: "devops-ops",
									task: "Redeploy Dokploy application app-42",
								},
							},
						],
					};
				}
				if (parentTurn === 2) {
					return { type: "text", text: "Started background DevOps job." };
				}
				if (parentTurn === 3) {
					return {
						type: "tool_calls",
						calls: [
							{
								id: "p_status_1",
								name: "subagent_status",
								arguments: { childConversationId: spawnedChildId },
							},
						],
					};
				}
				if (parentTurn === 4) {
					return { type: "text", text: "Waiting on your approval." };
				}
				if (parentTurn === 5) {
					return {
						type: "tool_calls",
						calls: [
							{
								id: "p_status_2",
								name: "subagent_status",
								arguments: { childConversationId: spawnedChildId },
							},
						],
					};
				}
				return { type: "text", text: "Redeploy finished." };
			});

			// Turn 1: Start background devops-ops subagent (returns immediately without blocking!)
			const startRes = await rt.harness.submitAndWait({
				conversationId: personalConv.conversationId,
				content: "Redeploy app-42 in the background",
			});
			expect(startRes.status).toBe("done");

			const t1 = await rt.harness.getTranscript(personalConv.conversationId);
			const startToolEntry = t1.find((e) => e.toolCallId === "p_start");
			const match = startToolEntry?.text?.match(/conversation #(\d+)/);
			expect(match).toBeTruthy();
			spawnedChildId = match![1]!;

			// Wait until the background devops-ops child parks at the approval gate
			let approvals = await rt.harness.listPendingApprovals(undefined, { tenant: TENANT });
			for (let i = 0; i < 40 && approvals.length === 0; i++) {
				await new Promise((resolve) => setTimeout(resolve, 25));
				approvals = await rt.harness.listPendingApprovals(undefined, { tenant: TENANT });
			}
			expect(approvals).toHaveLength(1);
			expect(redeployCount).toBe(0);

			// Turn 2: Parent checks subagent_status -> sees awaiting_approval + pending gate details
			await rt.harness.submitAndWait({
				conversationId: personalConv.conversationId,
				content: "Check status",
			});
			const t2 = await rt.harness.getTranscript(personalConv.conversationId);
			const statusEntry1 = t2.find((e) => e.toolCallId === "p_status_1");
			expect(statusEntry1?.text).toContain("awaiting_approval");
			expect(statusEntry1?.text).toContain("dokploy_redeploy");

			// Approve the parked tool gate on the child
			const gate = approvals[0]!;
			expect(gate.toolName).toBe("dokploy_redeploy");

			const delivery = await rt.harness.deliverSignal({
				taskId: gate.taskId,
				signalName: gate.signalName,
				key: gate.signalKey,
				payload: { approved: true, reviewer: "kevin", note: "Ship it" },
			});
			expect(delivery.status).toBe("delivered");

			await rt.harness.waitForIdle(spawnedChildId);
			expect(redeployCount).toBe(1);

			// Turn 3: Parent checks subagent_status -> sees done + answer!
			await rt.harness.submitAndWait({
				conversationId: personalConv.conversationId,
				content: "Check status again",
			});
			const t3 = await rt.harness.getTranscript(personalConv.conversationId);
			const statusEntry2 = t3.find((e) => e.toolCallId === "p_status_2");
			expect(statusEntry2?.text).toContain("status=done");
			expect(statusEntry2?.text).toContain("dep-99");
		} finally {
			await rt.close();
		}
	});

	it("exposes /profiles, /conversations, and HMAC-verified /webhooks/:source routes", async () => {
		const rt = await bootstrapHarness({
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true },
			sleepCycleScheduler: false,
		});
		const secret = "whsec_test_super_secret";
		const app = createHttpServer(rt.harness, {
			auth: () => TENANT,
			webhook: {
				secret,
				tenantId: TENANT.tenantId,
				userId: TENANT.userId,
				profile: "devops-triage",
			},
		});

		try {
			// GET /profiles
			const profRes = await app.request("/profiles");
			expect(profRes.status).toBe(200);
			const profJson = (await profRes.json()) as { profiles: Array<{ name: string }> };
			const names = profJson.profiles.map((p) => p.name);
			expect(names).toEqual(expect.arrayContaining(["personal", "devops-triage", "devops-ops", "researcher"]));

			// POST /conversations with profile + GET /conversations filter
			const createRes = await app.request("/conversations", {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify({ profile: "personal" }),
			});
			expect(createRes.status).toBe(201);
			const created = (await createRes.json()) as { conversationId: string; profile: string };
			expect(created.profile).toBe("personal");

			const listRes = await app.request("/conversations?profile=personal");
			expect(listRes.status).toBe(200);
			const listed = (await listRes.json()) as { conversations: Array<{ conversationId: string; profile?: string }> };
			expect(listed.conversations.some((c) => c.conversationId === created.conversationId)).toBe(true);

			// POST /webhooks/github without valid signature -> 401
			const badWh = await app.request("/webhooks/github", {
				method: "POST",
				headers: { "content-type": "application/json", "x-hub-signature-256": "sha256=" + "0".repeat(64) },
				body: JSON.stringify({ action: "completed", conclusion: "failure" }),
			});
			expect(badWh.status).toBe(401);

			// POST /webhooks/dokploy with valid HMAC-SHA256 signature -> 202 and spawns devops-triage
			const payload = JSON.stringify({ event: "deployment.failed", applicationId: "app-77", error: "OOMKilled" });
			const sig = "sha256=" + createHmac("sha256", secret).update(payload, "utf8").digest("hex");
			const goodWh = await app.request("/webhooks/dokploy", {
				method: "POST",
				headers: { "content-type": "application/json", "x-helios-signature": sig },
				body: payload,
			});
			expect(goodWh.status).toBe(202);
			const whBody = (await goodWh.json()) as { conversationId: string; profile: string; accepted: boolean };
			expect(whBody.accepted).toBe(true);
			expect(whBody.profile).toBe("devops-triage");

			await rt.harness.waitForIdle(whBody.conversationId);
			const whConv = await rt.harness.getConversation(whBody.conversationId);
			expect(whConv?.profile).toBe("devops-triage");
			expect(whConv?.mode).toBe("plan");
		} finally {
			await rt.close();
		}
	});

	it("enforces MCP allowedMcpServers per profile and readOnlyTools globs in devops-triage", async () => {
		const fakeDokployTransport: McpTransport = {
			async send(req) {
				if (req.method === "initialize") return { jsonrpc: "2.0", id: req.id, result: { protocolVersion: "2025-03-26" } };
				if (req.method === "tools/list") {
					return {
						jsonrpc: "2.0",
						id: req.id,
						result: {
							tools: [
								// No readOnlyHint annotation — relies on readOnlyTools globs!
								{ name: "application-one", description: "Read app", inputSchema: { type: "object", properties: {} } },
								{ name: "application-redeploy", description: "Redeploy app", inputSchema: { type: "object", properties: {} } },
							],
						},
					};
				}
				if (req.method === "tools/call") {
					return {
						jsonrpc: "2.0",
						id: req.id,
						result: { content: [{ type: "text", text: "app=api status=running" }] },
					};
				}
				return { jsonrpc: "2.0", id: req.id, result: {} };
			},
		};

		const rt = await bootstrapHarness({
			config: { piDbPath: ":memory:", appDbPath: ":memory:", useMockModels: true },
			sleepCycleScheduler: false,
			mcpServers: [
				{
					name: "dokploy",
					transport: fakeDokployTransport,
					readOnlyTools: ["*-one", "*-all*", "*-readLogs"],
				},
			],
		});

		try {
			const triageConv = await rt.harness.createConversation({
				tenant: TENANT,
				profile: "devops-triage",
			});

			rt.testModel.enqueueMainMany([
				{
					type: "tool_calls",
					calls: [{ id: "m1", name: "mcp_discover", arguments: { server: "dokploy" } }],
				},
				{
					type: "tool_calls",
					calls: [
						{ id: "m2", name: "mcp_dokploy__application-one", arguments: {} },
						// Must be blocked in devops-triage Plan Mode!
						{ id: "m3", name: "mcp_dokploy__application-redeploy", arguments: {} },
					],
				},
				{ type: "text", text: "Inspected app via Dokploy MCP." },
			]);

			const res = await rt.harness.submitAndWait({
				conversationId: triageConv.conversationId,
				content: "Inspect Dokploy via MCP",
			});
			expect(res.status).toBe("done");

			const transcript = await rt.harness.getTranscript(triageConv.conversationId);
			const readRes = transcript.find((e) => e.toolCallId === "m2");
			const mutRes = transcript.find((e) => e.toolCallId === "m3");
			expect(readRes?.isError).toBe(false);
			expect(readRes?.text).toContain("app=api status=running");
			expect(mutRes?.isError).toBe(true);
			expect(mutRes?.text).toContain("Plan mode active");
		} finally {
			await rt.close();
		}
	});
});
