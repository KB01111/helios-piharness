import path from "node:path";
import type { Context } from "@earendil-works/chord/context";
import type { ToolExecutionApi, ToolExecutionResult, ToolRegistration } from "@earendil-works/pi-durable";
import { describe, expect, it } from "vitest";
import { createMcpAdapterExtension, syncMcpServerToolsToRegistry } from "../src/extensions/mcp-adapter.ext.js";
import { loadSkillCatalog } from "../src/extensions/skills-loader.ext.js";
import type { ConversationMetaState } from "../src/harness/app-documents.js";
import { HarnessRegistryManager } from "../src/harness/registry.js";
import {
	formatMcpToolName,
	McpRegistry,
	parseMcpServersEnv,
	StdioMcpTransport,
	type McpJsonRpcRequest,
	type McpJsonRpcResponse,
	type McpTransport,
} from "../src/mcp/mcp-client.js";
import {
	createDokployToolPack,
	DOKPLOY_READ_ONLY_TOOLS,
	DOKPLOY_TOOL_PERMISSIONS,
} from "../src/tools/dokploy.tools.js";
import {
	createGitHubToolPack,
	GITHUB_READ_ONLY_TOOLS,
	GITHUB_TOOL_PERMISSIONS,
} from "../src/tools/github.tools.js";
import {
	createVpsSshToolPack,
	validateSafeExecCommand,
	VPS_READ_ONLY_TOOLS,
	VPS_TOOL_PERMISSIONS,
	type SshExecResult,
	type SshExecutor,
} from "../src/tools/vps-ssh.tools.js";

function createMockApi(metaOverrides?: Partial<ConversationMetaState>): ToolExecutionApi {
	const meta: ConversationMetaState = {
		tenant: {
			tenantId: "tenant-devops",
			userId: "user-devops",
			permissions: ["devops:read", "devops:write", "github:read", "github:write", "dokploy:read", "dokploy:write", "mcp:read", "mcp:write"],
			workspaceId: null,
			metadata: null,
		},
		createdAt: 1_700_000_000_000,
		frozenCoreMemory: "",
		frozenCoreMemoryAt: 0,
		frozenSkillsIndex: "",
		enabledToolPacks: [],
		forkedFrom: null,
		subagentDepth: 0,
		parentConversationId: null,
		profile: "devops-ops",
		allowedMcpServers: null,
		memoryUserId: null,
		...metaOverrides,
	};

	return {
		conversationId: 1 as unknown as ToolExecutionApi["conversationId"],
		taskId: 1 as unknown as ToolExecutionApi["taskId"],
		callId: "call-test",
		now: () => Date.now(),
		snapshot: async () => meta,
	} as unknown as ToolExecutionApi;
}

const MOCK_CTX = {} as Context;

async function execTool(
	tools: readonly ToolRegistration[],
	name: string,
	args: Record<string, unknown>,
	api: ToolExecutionApi = createMockApi(),
): Promise<ToolExecutionResult> {
	const tool = tools.find((t) => t.name === name);
	if (!tool) throw new Error(`Tool "${name}" not found`);
	const res = await tool.execute(args as never, api as never, MOCK_CTX);
	const kind = (res as { kind?: string }).kind;
	if (kind === "sleep" || kind === "wait") {
		throw new Error(`Unexpected park from tool "${name}"`);
	}
	return res as ToolExecutionResult;
}

function toolText(res: ToolExecutionResult): string {
	return (res.output ?? [])
		.filter((b): b is { type: "text"; text: string } => b.type === "text")
		.map((b) => b.text)
		.join("\n");
}

function createFakeTransport(tools: Array<{ name: string; description: string; readOnlyHint?: boolean }>): McpTransport {
	return {
		async send(request: McpJsonRpcRequest): Promise<McpJsonRpcResponse> {
			if (request.method === "initialize") {
				return { jsonrpc: "2.0", id: request.id, result: { protocolVersion: "2025-03-26" } };
			}
			if (request.method === "tools/list") {
				return {
					jsonrpc: "2.0",
					id: request.id,
					result: {
						tools: tools.map((t) => ({
							name: t.name,
							description: t.description,
							inputSchema: { type: "object", properties: {} },
							...(t.readOnlyHint !== undefined ? { annotations: { readOnlyHint: t.readOnlyHint } } : {}),
						})),
					},
				};
			}
			if (request.method === "tools/call") {
				const params = request.params as { name: string };
				return {
					jsonrpc: "2.0",
					id: request.id,
					result: { content: [{ type: "text", text: `called:${params.name}` }] },
				};
			}
			return { jsonrpc: "2.0", id: request.id, error: { code: -32601, message: "Not found" } };
		},
	};
}

// ── 1. MCP readOnlyTools, StdioMcpTransport & allowedMcpServers ──────────────────────────────────────────

describe("MCP readOnlyTools, StdioMcpTransport & allowedMcpServers", () => {
	it("evaluates readOnlyTools glob patterns on McpRegistry and deferred MCP tools", async () => {
		const registry = new McpRegistry({
			servers: [
				{
					name: "dokploy",
					description: "Dokploy MCP",
					transport: createFakeTransport([
						{ name: "application-one", description: "Get one app" },
						{ name: "project-all", description: "List all projects" },
						{ name: "application-readLogs", description: "Read app logs" },
						{ name: "application-search", description: "Search apps" },
						{ name: "server-getServices", description: "Get server services" },
						{ name: "application-redeploy", description: "Redeploy app" },
						{ name: "application-delete", description: "Delete app" },
					]),
					readOnlyTools: ["*-one", "*-all*", "*-readLogs", "*-search", "*-get*"],
				},
			],
		});

		const descriptors = await registry.discoverTools("dokploy");
		expect(registry.isToolReadOnly(formatMcpToolName("dokploy", "application-one"))).toBe(true);
		expect(registry.isToolReadOnly(formatMcpToolName("dokploy", "project-all"))).toBe(true);
		expect(registry.isToolReadOnly(formatMcpToolName("dokploy", "application-readLogs"))).toBe(true);
		expect(registry.isToolReadOnly(formatMcpToolName("dokploy", "application-search"))).toBe(true);
		expect(registry.isToolReadOnly(formatMcpToolName("dokploy", "server-getServices"))).toBe(true);
		expect(registry.isToolReadOnly(formatMcpToolName("dokploy", "application-redeploy"))).toBe(false);
		expect(registry.isToolReadOnly(formatMcpToolName("dokploy", "application-delete"))).toBe(false);

		const regMgr = new HarnessRegistryManager();
		syncMcpServerToolsToRegistry(registry, regMgr, "dokploy", descriptors);
		const ext = regMgr.getRegistry().snapshot().extension("mcp:dokploy");
		expect(ext).toBeDefined();
		const oneTool = ext!.tools!.find((t) => t.name === formatMcpToolName("dokploy", "application-one"));
		const redeployTool = ext!.tools!.find((t) => t.name === formatMcpToolName("dokploy", "application-redeploy"));
		expect(oneTool?.replay).toBe("safe");
		expect(redeployTool?.replay).toBe("unsafe");
	});

	it("parses HTTP and stdio servers with readOnlyTools from MCP_SERVERS JSON", () => {
		const parsed = parseMcpServersEnv(
			JSON.stringify([
				{
					name: "http-srv",
					url: "https://mcp.example.com/rpc",
					readOnlyTools: ["*-get*", "*-list"],
				},
				{
					name: "stdio-srv",
					command: "node",
					args: ["server.js"],
					env: { API_TOKEN: "secret-env-token" },
					cwd: "/tmp",
					readOnly: false,
					readOnlyTools: ["*-one"],
				},
			]),
		);

		expect(parsed).toHaveLength(2);
		expect(parsed[0]).toMatchObject({
			name: "http-srv",
			url: "https://mcp.example.com/rpc",
			readOnlyTools: ["*-get*", "*-list"],
		});
		expect(parsed[1]).toMatchObject({
			name: "stdio-srv",
			command: "node",
			args: ["server.js"],
			env: { API_TOKEN: "secret-env-token" },
			cwd: "/tmp",
			readOnlyTools: ["*-one"],
		});
	});

	it("runs StdioMcpTransport end-to-end with a real child process and never leaks env in listServers()", async () => {
		const inlineServer = `
			const readline = require("node:readline");
			const rl = readline.createInterface({ input: process.stdin });
			rl.on("line", (line) => {
				if (!line.trim()) return;
				const req = JSON.parse(line);
				if (req.method === "initialize") {
					process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: "2025-03-26" } }) + "\\n");
				} else if (req.method === "tools/list") {
					process.stdout.write(JSON.stringify({
						jsonrpc: "2.0",
						id: req.id,
						result: {
							tools: [{
								name: "echo-one",
								description: "Echo input over stdio",
								inputSchema: { type: "object", properties: { msg: { type: "string" } } }
							}]
						}
					}) + "\\n");
				} else if (req.method === "tools/call") {
					const hasEnv = process.env.SECRET_STDIO_KEY === "top-secret-value";
					process.stdout.write(JSON.stringify({
						jsonrpc: "2.0",
						id: req.id,
						result: { content: [{ type: "text", text: "echo:" + req.params.arguments.msg + ":env=" + hasEnv }] }
					}) + "\\n");
				}
			});
		`;

		const registry = new McpRegistry({
			servers: [
				{
					name: "local-stdio",
					command: process.execPath,
					args: ["-e", inlineServer],
					env: { SECRET_STDIO_KEY: "top-secret-value" },
					readOnlyTools: ["*-one"],
					timeoutMs: 5000,
				},
			],
		});

		try {
			// Env must never appear in listServers()
			const beforeSummary = JSON.stringify(registry.listServers());
			expect(beforeSummary).not.toContain("top-secret-value");
			expect(beforeSummary).not.toContain("SECRET_STDIO_KEY");

			const tools = await registry.discoverTools("local-stdio");
			expect(tools).toHaveLength(1);
			expect(tools[0]!.name).toBe("echo-one");
			expect(registry.isToolReadOnly(formatMcpToolName("local-stdio", "echo-one"))).toBe(true);

			const callRes = await registry.callTool("local-stdio", "echo-one", { msg: "hello-stdio" });
			expect(callRes.content[0]?.text).toBe("echo:hello-stdio:env=true");

			const afterSummary = JSON.stringify(registry.listServers());
			expect(afterSummary).not.toContain("top-secret-value");
		} finally {
			await registry.close();
		}
	});

	it("rejects pending StdioMcpTransport requests when child process exits unexpectedly", async () => {
		const transport = new StdioMcpTransport({
			command: process.execPath,
			args: ["-e", "process.stderr.write('boom'); process.exit(2);"],
			timeoutMs: 5000,
		});
		try {
			await expect(
				transport.send({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} }),
			).rejects.toThrow(/exited|write failed/i);
		} finally {
			await transport.close();
		}
	});

	it("enforces ConversationMetaDoc.allowedMcpServers in mcp_list_servers and mcp_discover", async () => {
		const registry = new McpRegistry({
			servers: [
				{
					name: "allowed-srv",
					description: "Permitted server",
					transport: createFakeTransport([{ name: "ping-one", description: "Ping" }]),
				},
				{
					name: "blocked-srv",
					description: "Restricted server",
					transport: createFakeTransport([{ name: "secret-op", description: "Secret" }]),
				},
			],
		});
		const regMgr = new HarnessRegistryManager();
		const adapter = createMcpAdapterExtension({ mcpRegistry: registry, registryManager: regMgr });
		const restrictedApi = createMockApi({ allowedMcpServers: ["allowed-srv"] });

		const listRes = await execTool(adapter.tools!, "mcp_list_servers", {}, restrictedApi);
		expect(listRes.isError).toBeFalsy();
		expect(toolText(listRes)).toContain("allowed-srv");
		expect(toolText(listRes)).not.toContain("blocked-srv");

		const deniedDiscover = await execTool(adapter.tools!, "mcp_discover", { server: "blocked-srv" }, restrictedApi);
		expect(deniedDiscover.isError).toBe(true);
		expect(toolText(deniedDiscover)).toContain("not permitted");

		const allDiscover = await execTool(adapter.tools!, "mcp_discover", {}, restrictedApi);
		expect(allDiscover.isError).toBeFalsy();
		expect(toolText(allDiscover)).toContain("mcp_allowed-srv__ping-one");
		expect(toolText(allDiscover)).not.toContain("blocked-srv");
	});
});

// ── 2. VPS SSH ToolPack ──────────────────────────────────────────────────────────────────────────────────

describe("VPS SSH ToolPack", () => {
	it("exports expected read-only and permission metadata without exposing tenantId/userId", () => {
		expect(VPS_READ_ONLY_TOOLS).toEqual(["vps_inspect"]);
		expect(VPS_TOOL_PERMISSIONS).toEqual({ vps_inspect: "devops:read", vps_exec: "devops:write" });

		const pack = createVpsSshToolPack({ host: "198.51.100.10", executor: async () => ({ stdout: "", stderr: "", exitCode: 0 }) });
		for (const tool of pack.tools) {
			const props = (tool.parameters as { properties?: Record<string, unknown> }).properties ?? {};
			expect(props).not.toHaveProperty("tenantId");
			expect(props).not.toHaveProperty("userId");
		}
	});

	it("runs structured vps_inspect actions and rejects shell injection in target names", async () => {
		const executed: string[] = [];
		const executor: SshExecutor = async (command): Promise<SshExecResult> => {
			executed.push(command);
			return { stdout: `ran:${command}`, stderr: "", exitCode: 0 };
		};
		const pack = createVpsSshToolPack({ host: "vps.example.com", user: "deploy", executor });

		const psRes = await execTool(pack.tools, "vps_inspect", { action: "docker_ps" });
		expect(psRes.isError).toBeFalsy();
		expect(executed[0]).toContain("docker ps -a");

		const logsRes = await execTool(pack.tools, "vps_inspect", {
			action: "docker_logs",
			target: "api-prod_1.2",
			tail: 50,
		});
		expect(logsRes.isError).toBeFalsy();
		expect(executed[1]).toBe("docker logs --tail 50 --timestamps 'api-prod_1.2'");

		const dokployRes = await execTool(pack.tools, "vps_inspect", { action: "dokploy_status" });
		expect(dokployRes.isError).toBeFalsy();
		expect(executed[2]).toContain("name=dokploy");
		expect(executed[2]).toContain("name=traefik");

		// Shell injection attempts must be blocked before calling executor
		const beforeCount = executed.length;
		for (const badTarget of ["web; rm -rf /", "$(id)", "web`whoami`", "../etc", "-flag"]) {
			const badRes = await execTool(pack.tools, "vps_inspect", {
				action: "docker_logs",
				target: badTarget,
			});
			expect(badRes.isError).toBe(true);
		}
		const badUnit = await execTool(pack.tools, "vps_inspect", {
			action: "systemctl_status",
			target: "docker; reboot",
		});
		expect(badUnit.isError).toBe(true);
		expect(executed.length).toBe(beforeCount);
	});

	it("hard-blocks catastrophic commands in validateSafeExecCommand and vps_exec", async () => {
		const dangerousCommands = [
			"rm -rf /",
			"rm -rf /*",
			"rm -r -f /",
			"rm -f -r /etc",
			"rm --recursive --force /var",
			"sudo rm -fr /etc",
			"mkfs.ext4 /dev/sda1",
			"dd if=/dev/zero of=/dev/sda bs=1M",
			":(){ :|:& };:",
			"chmod -R 777 /",
			"echo 'root::0:0:::' >> /etc/shadow",
			"echo 'ssh-rsa AAAA' >> ~/.ssh/authorized_keys",
			"shutdown -h now",
			"reboot",
			"poweroff",
			"init 0",
		];

		for (const cmd of dangerousCommands) {
			const verdict = validateSafeExecCommand(cmd);
			expect(verdict.ok, `expected "${cmd}" to be blocked`).toBe(false);
		}

		expect(validateSafeExecCommand("docker restart my-api").ok).toBe(true);
		expect(validateSafeExecCommand("ls -la /var/log/nginx").ok).toBe(true);

		let execCalls = 0;
		const pack = createVpsSshToolPack({
			host: "vps.example.com",
			executor: async (cmd) => {
				execCalls++;
				return { stdout: `ok:${cmd}`, stderr: "", exitCode: 0 };
			},
		});

		const blocked = await execTool(pack.tools, "vps_exec", { command: "rm -rf /*" });
		expect(blocked.isError).toBe(true);
		expect(toolText(blocked)).toContain("Blocked unsafe VPS command");
		expect(execCalls).toBe(0);

		const allowed = await execTool(pack.tools, "vps_exec", { command: "docker restart web-1" });
		expect(allowed.isError).toBeFalsy();
		expect(toolText(allowed)).toContain("ok:docker restart web-1");
		expect(execCalls).toBe(1);
	});
});

// ── 3. GitHub ToolPack ───────────────────────────────────────────────────────────────────────────────────

describe("GitHub ToolPack", () => {
	function jsonResponse(body: unknown, status = 200): Response {
		return new Response(body === undefined ? null : JSON.stringify(body), {
			status,
			headers: { "content-type": "application/json" },
		});
	}

	it("supports read tools, sends Bearer auth with redirect:error, and enforces allowedRepos", async () => {
		const requests: Array<{ url: string; method: string; init?: RequestInit }> = [];
		const fetchImpl: typeof fetch = async (input, init) => {
			const url = String(input);
			requests.push({ url, method: init?.method ?? "GET", init });
			if (url.endsWith("/repos/acme/api")) {
				return jsonResponse({
					full_name: "acme/api",
					default_branch: "main",
					private: true,
					language: "TypeScript",
					open_issues_count: 3,
				});
			}
			if (url.includes("/repos/acme/api/commits")) {
				return jsonResponse([{ sha: "abcdef1234567", commit: { message: "fix: healthcheck", author: { name: "dev" } } }]);
			}
			if (url.includes("/repos/acme/api/pulls?state=open")) {
				return jsonResponse([{ number: 12, title: "Update deps" }]);
			}
			if (url.includes("/repos/acme/api/contents/src/app.ts")) {
				return jsonResponse({
					type: "file",
					path: "src/app.ts",
					sha: "111222333",
					size: 16,
					encoding: "base64",
					content: Buffer.from("export const x = 1;\n", "utf8").toString("base64"),
				});
			}
			if (url.includes("/repos/acme/api/actions/runs/99/jobs")) {
				return jsonResponse({
					jobs: [
						{
							id: 501,
							name: "test",
							status: "completed",
							conclusion: "failure",
							steps: [
								{ number: 1, name: "Checkout", conclusion: "success" },
								{ number: 2, name: "Run vitest", conclusion: "failure" },
							],
						},
					],
				});
			}
			return jsonResponse({ message: "Not Found" }, 404);
		};

		expect(GITHUB_READ_ONLY_TOOLS).toContain("github_repo_overview");
		expect(GITHUB_TOOL_PERMISSIONS.github_create_branch_and_commit).toBe("github:write");

		const pack = createGitHubToolPack({
			token: "ghp_super_secret_test_token_value",
			defaultOwner: "acme",
			allowedRepos: ["acme/api"],
			fetchImpl,
		});

		// Unauthorized repo refused BEFORE any HTTP request
		const denied = await execTool(pack.tools, "github_repo_overview", { owner: "other", repo: "secret" });
		expect(denied.isError).toBe(true);
		expect(toolText(denied)).toContain("not permitted");
		expect(requests.length).toBe(0);

		// Repo overview
		const overview = await execTool(pack.tools, "github_repo_overview", { repo: "api" });
		expect(overview.isError).toBeFalsy();
		expect(toolText(overview)).toContain("acme/api");
		expect(toolText(overview)).toContain("fix: healthcheck");
		expect(toolText(overview)).toContain("Open PRs: 1");

		// Verify security headers & redirect: "error"
		expect(requests[0]!.init?.redirect).toBe("error");
		const headers = requests[0]!.init?.headers as Record<string, string>;
		expect(headers.authorization).toBe("Bearer ghp_super_secret_test_token_value");

		// Read file base64 decoding
		const fileRes = await execTool(pack.tools, "github_read_file", { repo: "api", path: "src/app.ts" });
		expect(fileRes.isError).toBeFalsy();
		expect(toolText(fileRes)).toContain("export const x = 1;");

		// Workflow jobs with failed step highlighted
		const jobsRes = await execTool(pack.tools, "github_workflow_jobs", { repo: "api", runId: 99 });
		expect(jobsRes.isError).toBeFalsy();
		expect(toolText(jobsRes)).toContain("Run vitest");
	});

	it("refuses direct commits to main, master, or custom default branch, and commits cleanly to feature branches", async () => {
		const calls: Array<{ method: string; url: string; body?: unknown }> = [];
		const fetchImpl: typeof fetch = async (input, init) => {
			const url = String(input);
			const method = init?.method ?? "GET";
			const body = typeof init?.body === "string" ? JSON.parse(init.body) : undefined;
			calls.push({ method, url, body });

			if (method === "GET" && url.endsWith("/repos/acme/web")) {
				return jsonResponse({ default_branch: "develop" });
			}
			if (method === "GET" && url.endsWith("/repos/acme/web/git/ref/heads/develop")) {
				return jsonResponse({ object: { sha: "base-sha-123456" } });
			}
			if (method === "POST" && url.endsWith("/repos/acme/web/git/refs")) {
				return jsonResponse({ ref: "refs/heads/fix/ci-build" }, 201);
			}
			if (method === "GET" && url.includes("/repos/acme/web/contents/Dockerfile")) {
				return jsonResponse({ sha: "old-file-sha" });
			}
			if (method === "PUT" && url.endsWith("/repos/acme/web/contents/Dockerfile")) {
				return jsonResponse({ commit: { sha: "new-commit-sha-999", html_url: "https://github.com/acme/web/commit/999" } });
			}
			if (method === "POST" && url.endsWith("/repos/acme/web/pulls")) {
				return jsonResponse({ number: 42, title: "Fix CI Dockerfile", html_url: "https://github.com/acme/web/pull/42" }, 201);
			}
			return jsonResponse({ message: "unexpected" }, 404);
		};

		const pack = createGitHubToolPack({ token: "ghp_test", defaultOwner: "acme", fetchImpl });

		// Refuses main & master immediately without calling GitHub
		for (const protectedBranch of ["main", "master", "refs/heads/main"]) {
			const res = await execTool(pack.tools, "github_create_branch_and_commit", {
				repo: "web",
				newBranch: protectedBranch,
				filePath: "Dockerfile",
				content: "FROM node:22",
				commitMessage: "oops",
			});
			expect(res.isError).toBe(true);
			expect(toolText(res)).toContain("Refused");
		}
		expect(calls.length).toBe(0);

		// Refuses custom default branch ("develop") after querying repo metadata
		const customDefault = await execTool(pack.tools, "github_create_branch_and_commit", {
			repo: "web",
			newBranch: "develop",
			filePath: "Dockerfile",
			content: "FROM node:22",
			commitMessage: "oops",
		});
		expect(customDefault.isError).toBe(true);
		expect(toolText(customDefault)).toContain("default branch");

		// Succeeds on feature branch
		const okCommit = await execTool(pack.tools, "github_create_branch_and_commit", {
			repo: "web",
			newBranch: "fix/ci-build",
			filePath: "Dockerfile",
			content: "FROM node:22-alpine\n",
			commitMessage: "fix: update node base image",
		});
		expect(okCommit.isError).toBeFalsy();
		expect(toolText(okCommit)).toContain("new-commit-sha-999");

		// PR rejects head === "main" and head === base
		const badPrMain = await execTool(pack.tools, "github_open_pr", {
			repo: "web",
			title: "Bad",
			body: "Bad",
			head: "main",
			base: "develop",
		});
		expect(badPrMain.isError).toBe(true);

		const badPrSame = await execTool(pack.tools, "github_open_pr", {
			repo: "web",
			title: "Bad",
			body: "Bad",
			head: "fix/ci-build",
			base: "fix/ci-build",
		});
		expect(badPrSame.isError).toBe(true);

		const okPr = await execTool(pack.tools, "github_open_pr", {
			repo: "web",
			title: "Fix CI Dockerfile",
			body: "Updates base image.",
			head: "fix/ci-build",
		});
		expect(okPr.isError).toBeFalsy();
		expect(toolText(okPr)).toContain("Opened PR #42");
	});
});

// ── 4. Dokploy ToolPack ──────────────────────────────────────────────────────────────────────────────────

describe("Dokploy ToolPack", () => {
	it("rejects non-http(s) baseUrl and verifies read/write tools + credential & redirect safety", async () => {
		expect(() => createDokployToolPack({ baseUrl: "file:///etc/passwd", apiKey: "k" })).toThrow(/Unsupported Dokploy URL protocol/);
		expect(DOKPLOY_READ_ONLY_TOOLS).toContain("dokploy_list_projects");
		expect(DOKPLOY_TOOL_PERMISSIONS.dokploy_redeploy).toBe("dokploy:write");

		const recorded: Array<{ url: string; method: string; init?: RequestInit }> = [];
		const fetchImpl: typeof fetch = async (input, init) => {
			const url = String(input);
			const method = init?.method ?? "GET";
			recorded.push({ url, method, init });

			if (url.endsWith("/project.all")) {
				return new Response(JSON.stringify([{ projectId: "proj-1", name: "helios" }]), {
					status: 200,
					headers: { "content-type": "application/json" },
				});
			}
			if (url.includes("/deployment.all?applicationId=app-1")) {
				return new Response(JSON.stringify([{ deploymentId: "dep-9", status: "error" }]), {
					status: 200,
					headers: { "content-type": "application/json" },
				});
			}
			if (url.includes("/deployment.readLogs?deploymentId=dep-9")) {
				return new Response("Error: container exited with code 137 (OOM)", {
					status: 200,
					headers: { "content-type": "text/plain" },
				});
			}
			if (url.includes("/server.one?serverId=srv-1")) {
				return new Response(JSON.stringify({ serverId: "srv-1", name: "prod-vps" }), {
					status: 200,
					headers: { "content-type": "application/json" },
				});
			}
			if (url.includes("/server.validate?serverId=srv-1")) {
				return new Response(JSON.stringify({ ok: true }), {
					status: 200,
					headers: { "content-type": "application/json" },
				});
			}
			if (method === "POST" && url.endsWith("/application.redeploy")) {
				return new Response(JSON.stringify({ status: "queued" }), {
					status: 200,
					headers: { "content-type": "application/json" },
				});
			}
			if (method === "POST" && url.endsWith("/application.saveEnvironment")) {
				return new Response("", { status: 200 });
			}
			if (method === "POST" && url.endsWith("/compose.stop")) {
				return new Response(JSON.stringify({ stopped: true }), {
					status: 200,
					headers: { "content-type": "application/json" },
				});
			}
			return new Response(JSON.stringify({ message: "Upstream error" }), { status: 500 });
		};

		const pack = createDokployToolPack({
			baseUrl: "https://dokploy.example.com/api/",
			apiKey: "dk_live_super_secret_api_key",
			fetchImpl,
		});

		const projects = await execTool(pack.tools, "dokploy_list_projects", {});
		expect(projects.isError).toBeFalsy();
		expect(toolText(projects)).toContain("proj-1");

		// Verify x-api-key header & redirect: "error"
		expect(recorded[0]!.init?.redirect).toBe("error");
		const headers = recorded[0]!.init?.headers as Record<string, string>;
		expect(headers["x-api-key"]).toBe("dk_live_super_secret_api_key");

		const deps = await execTool(pack.tools, "dokploy_list_deployments", {
			targetType: "application",
			targetId: "app-1",
		});
		expect(deps.isError).toBeFalsy();
		expect(toolText(deps)).toContain("dep-9");

		const logs = await execTool(pack.tools, "dokploy_read_logs", {
			targetType: "deployment",
			targetId: "dep-9",
			tail: 50,
		});
		expect(logs.isError).toBeFalsy();
		expect(toolText(logs)).toContain("code 137");

		const srv = await execTool(pack.tools, "dokploy_server_status", { serverId: "srv-1" });
		expect(srv.isError).toBeFalsy();
		expect(toolText(srv)).toContain("prod-vps");

		const redeploy = await execTool(pack.tools, "dokploy_redeploy", {
			targetType: "application",
			targetId: "app-1",
			title: "Hotfix redeploy",
		});
		expect(redeploy.isError).toBeFalsy();
		expect(toolText(redeploy)).toContain("Triggered Dokploy redeploy");

		// Env update must NEVER echo secret values back into tool output
		const envUpdate = await execTool(pack.tools, "dokploy_update_env", {
			targetType: "application",
			targetId: "app-1",
			env: "DATABASE_URL=postgres://user:ultra_secret_pw@db:5432/app\nNODE_ENV=production",
		});
		expect(envUpdate.isError).toBeFalsy();
		expect(toolText(envUpdate)).toContain("2 variable line(s)");
		expect(toolText(envUpdate)).not.toContain("ultra_secret_pw");

		const stop = await execTool(pack.tools, "dokploy_control_service", {
			targetType: "compose",
			targetId: "cmp-1",
			action: "stop",
		});
		expect(stop.isError).toBeFalsy();
		expect(toolText(stop)).toContain('"stop"');

		// Error responses must never leak apiKey
		const errRes = await execTool(pack.tools, "dokploy_get_application", { applicationId: "missing" });
		expect(errRes.isError).toBe(true);
		expect(toolText(errRes)).not.toContain("dk_live_super_secret_api_key");
	});

	it("enforces bounded response sizes on Dokploy HTTP reads", async () => {
		const pack = createDokployToolPack({
			baseUrl: "https://dokploy.example.com/api",
			apiKey: "dk_test",
			maxResponseBytes: 64,
			fetchImpl: async () => new Response("x".repeat(200), { status: 200 }),
		});

		const res = await execTool(pack.tools, "dokploy_list_projects", {});
		expect(res.isError).toBe(true);
		expect(toolText(res)).toContain("too large");
	});
});

// ── 5. DevOps Skills Catalog ─────────────────────────────────────────────────────────────────────────────

describe("DevOps SKILL.md catalog", () => {
	it("loads all three new DevOps skills with expected tags", () => {
		const skillsDir = path.resolve(process.cwd(), "skills");
		const catalog = loadSkillCatalog(skillsDir);
		const byName = new Map(catalog.map((s) => [s.name, s]));

		for (const name of ["dokploy-deploy-triage", "vps-health-diagnostics", "github-ci-and-pr-fix"]) {
			const entry = byName.get(name);
			expect(entry, `missing skill "${name}"`).toBeDefined();
			expect(entry!.tags).toContain("devops");
		}
	});
});
