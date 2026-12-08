import { BACKGROUND_CONTEXT } from "@earendil-works/chord/context";
import { describe, expect, it } from "vitest";
import { DEFAULT_PERMISSIONS, type TenantContext } from "../src/contracts/tenant-context.js";
import { createCorePromptExtension } from "../src/extensions/core-prompt.ext.js";
import { createGuardShapingExtension, ToolGateApprovalSignal } from "../src/extensions/guard-shaping.ext.js";
import {
	AgentProfileRegistry,
	createDefaultAgentProfileRegistry,
	DEFAULT_AGENT_PROFILES,
	resolveProfileMemoryUserId,
} from "../src/harness/agent-profiles.js";
import {
	ConversationMetaDoc,
	ConversationModeDoc,
	serializeTenantForDoc,
} from "../src/harness/app-documents.js";
import { HarnessRegistryManager } from "../src/harness/registry.js";
import { AppDatabase } from "../src/memory/db.js";
import { SqliteArtifactStore, SqliteMemoryService, SqliteTelemetryStore } from "../src/memory/sqlite-memory.js";
import { SqlitePersonalStore } from "../src/personal/personal-store.js";
import { HostRuntime } from "../src/runtime/host-runtime.js";
import { createModelCatalog } from "../src/runtime/model-catalog.js";
import { PermissionAuditStore } from "../src/security/permission-policy.js";
import {
	createPersonalToolPack,
	PERSONAL_READ_ONLY_TOOLS,
	PERSONAL_TOOL_PERMISSIONS,
} from "../src/tools/personal.tools.js";
import { createSubagentToolPack, narrowSubagentPermissions } from "../src/tools/subagent.tools.js";

const TENANT_A_USER_1: TenantContext = {
	tenantId: "tenant-a",
	userId: "alice",
	permissions: [...DEFAULT_PERMISSIONS],
};

const TENANT_A_USER_2: TenantContext = {
	tenantId: "tenant-a",
	userId: "bob",
	permissions: [...DEFAULT_PERMISSIONS],
};

const TENANT_B_USER_1: TenantContext = {
	tenantId: "tenant-b",
	userId: "alice",
	permissions: [...DEFAULT_PERMISSIONS],
};

async function createIsolatedHarness(options?: {
	now?: () => number;
	extraToolPack?: "subagents";
	permissionRules?: readonly { tool: string; tier: "allow" | "ask" | "deny"; reason?: string }[];
}) {
	let clock = 1_700_000_000_000;
	const now = options?.now ?? (() => clock);
	const appDb = AppDatabase.open({ dbPath: ":memory:" });
	const memory = new SqliteMemoryService(appDb, { now });
	const artifacts = new SqliteArtifactStore(appDb, { now });
	const telemetry = new SqliteTelemetryStore(appDb, { now });
	const personalStore = new SqlitePersonalStore(appDb.db, { now });
	const auditStore = new PermissionAuditStore(appDb.db, { now });
	const profileRegistry = createDefaultAgentProfileRegistry();

	const capabilities = {
		memory,
		artifacts,
		telemetry,
		skillsDir: "./skills",
		maxToolOutputBytes: 6144,
		staleSkillDays: 30,
	};

	const catalog = createModelCatalog({
		mainModel: { provider: "test", modelId: "main" },
		fastModel: { provider: "test", modelId: "fast" },
		useMockModels: true,
	});

	const registryManager = new HarnessRegistryManager();
	registryManager.installCoreExtension(createCorePromptExtension({ staticSystemPrompt: "Test harness." }));
	registryManager.installCoreExtension(
		createGuardShapingExtension({
			capabilities,
			toolPermissions: {
				...PERSONAL_TOOL_PERMISSIONS,
				subagent_start: "subagent:spawn",
				subagent_status: "subagent:spawn",
			},
			readOnlyTools: [...PERSONAL_READ_ONLY_TOOLS, "subagent_status"],
			auditStore,
			...(options?.permissionRules ? { permissionPolicy: { defaultTier: "allow", rules: options.permissionRules } } : {}),
		}),
	);

	registryManager.registerToolPack(createPersonalToolPack(personalStore), { enabled: true });
	if (options?.extraToolPack === "subagents") {
		registryManager.registerToolPack(
			createSubagentToolPack({
				defaultModel: catalog.mainModel,
				profileRegistry,
				registryManager,
				auditStore,
				capabilities,
				maxDepth: 2,
				maxTurns: 8,
				timeoutMs: 30_000,
			}),
			{ enabled: true },
		);
	}

	const hostRuntime = await HostRuntime.open({
		piDbPath: ":memory:",
		tablePrefix: "pi_",
		models: catalog.models,
		registry: registryManager.getRegistry(),
		now,
		autoResume: true,
	});

	const createConv = async (tenant: TenantContext, mode: "execute" | "plan" = "execute") => {
		const conv = await hostRuntime.harness.createConversation(
			{
				ownership: { kind: "ownerless" },
				agent: { model: { provider: "test", modelId: "main" }, maxTurns: 10 },
				init: async (tx, id) => {
					const meta = await tx.doc(ConversationMetaDoc, id);
					meta.tenant = serializeTenantForDoc(tenant);
					meta.createdAt = now();
					meta.enabledToolPacks = registryManager.getEnabledPackNames();
					meta.subagentDepth = 0;
					meta.parentConversationId = null;

					if (mode !== "execute") {
						const modeDoc = await tx.doc(ConversationModeDoc, id);
						modeDoc.mode = mode;
						modeDoc.updatedAt = now();
					}
				},
			},
			BACKGROUND_CONTEXT,
		);
		return conv;
	};

	return {
		appDb,
		personalStore,
		auditStore,
		profileRegistry,
		registryManager,
		testModel: catalog.testModel,
		hostRuntime,
		createConv,
		advanceClock: (ms: number) => {
			clock += ms;
		},
		close: async () => {
			await hostRuntime.close();
			appDb.close();
		},
	};
}

describe("SqlitePersonalStore", () => {
	it("creates, filters, updates, and deletes tasks with strict tenant & user isolation", () => {
		let nowMs = 1_700_000_000_000;
		const appDb = AppDatabase.open({ dbPath: ":memory:" });
		try {
			const store = new SqlitePersonalStore(appDb.db, { now: () => nowMs });

			const t1 = store.createTask("tenant-a", "alice", {
				title: "Renew SSL certificate",
				notes: "Check Traefik acme.json",
				priority: "high",
				dueAt: nowMs - 60_000,
				tags: ["Ops", "security"],
			});
			nowMs += 1000;
			const t2 = store.createTask("tenant-a", "alice", {
				title: "Buy groceries",
				priority: "low",
				dueAt: nowMs + 86_400_000,
				tags: ["home"],
			});
			// Different user in same tenant & same user in different tenant
			store.createTask("tenant-a", "bob", { title: "Bob secret task", priority: "urgent", tags: ["ops"] });
			store.createTask("tenant-b", "alice", { title: "Tenant B task", priority: "high", tags: ["ops"] });

			const aliceTasks = store.listTasks("tenant-a", "alice");
			expect(aliceTasks.map((t) => t.id)).toEqual([t1.id, t2.id]);

			expect(store.listTasks("tenant-a", "alice", { priority: "high" }).map((t) => t.id)).toEqual([t1.id]);
			expect(store.listTasks("tenant-a", "alice", { tag: "ops" }).map((t) => t.id)).toEqual([t1.id]);

			// Cross-user and cross-tenant reads/mutations fail closed
			expect(store.getTask("tenant-a", "bob", t1.id)).toBeUndefined();
			expect(store.getTask("tenant-b", "alice", t1.id)).toBeUndefined();
			expect(store.updateTask("tenant-a", "bob", t1.id, { status: "done" })).toBeUndefined();
			expect(store.deleteTask("tenant-b", "alice", t1.id)).toBe(false);

			// Owner updates status and clears dueAt
			nowMs += 5000;
			const updated = store.updateTask("tenant-a", "alice", t1.id, {
				status: "done",
				dueAt: null,
				notes: "Renewed cleanly",
			});
			expect(updated?.status).toBe("done");
			expect(updated?.dueAt).toBeUndefined();
			expect(updated?.notes).toBe("Renewed cleanly");
			expect(store.listTasks("tenant-a", "alice", { status: "done" }).map((t) => t.id)).toEqual([t1.id]);

			expect(store.deleteTask("tenant-a", "alice", t2.id)).toBe(true);
			expect(store.getTask("tenant-a", "alice", t2.id)).toBeUndefined();
		} finally {
			appDb.close();
		}
	});

	it("saves, searches (pinned first), updates, deletes notes and prevents cross-tenant id collisions", () => {
		let nowMs = 1_700_000_000_000;
		const appDb = AppDatabase.open({ dbPath: ":memory:" });
		try {
			const store = new SqlitePersonalStore(appDb.db, { now: () => nowMs });

			const n1 = store.saveNote("tenant-a", "alice", {
				title: "Weekly Goals",
				body: "Ship personal assistant tools and Dokploy compose file.",
				tags: ["planning", "work"],
				pinned: true,
			});
			nowMs += 2000;
			const n2 = store.saveNote("tenant-a", "alice", {
				title: "Coffee Notes",
				body: "Ethiopia washed pour-over recipe.",
				tags: ["personal"],
				pinned: false,
			});
			store.saveNote("tenant-b", "alice", {
				title: "Tenant B Goals",
				body: "Confidential Dokploy notes.",
				pinned: true,
			});

			// Pinned notes sort ahead of newer unpinned notes
			const all = store.searchNotes("tenant-a", "alice");
			expect(all.map((n) => n.id)).toEqual([n1.id, n2.id]);

			// Keyword + tag search scoped strictly to tenant-a/alice
			const matches = store.searchNotes("tenant-a", "alice", { query: "dokploy" });
			expect(matches.map((n) => n.id)).toEqual([n1.id]);
			expect(store.searchNotes("tenant-a", "alice", { tag: "personal" }).map((n) => n.id)).toEqual([n2.id]);

			// Update by ID
			nowMs += 1000;
			const edited = store.saveNote("tenant-a", "alice", {
				id: n2.id,
				title: "Coffee Notes v2",
				body: "Updated ratio 1:16",
			});
			expect(edited.id).toBe(n2.id);
			expect(edited.title).toBe("Coffee Notes v2");
			expect(edited.tags).toEqual(["personal"]);

			// Another tenant/user CANNOT overwrite Alice's note by passing its id
			expect(() =>
				store.saveNote("tenant-a", "bob", {
					id: n1.id,
					title: "Hijacked",
					body: "Tampered",
				}),
			).toThrow(/not found/i);
			expect(store.getNote("tenant-a", "alice", n1.id)?.title).toBe("Weekly Goals");

			expect(store.deleteNote("tenant-a", "bob", n1.id)).toBe(false);
			expect(store.deleteNote("tenant-a", "alice", n1.id)).toBe(true);
		} finally {
			appDb.close();
		}
	});

	it("manages reminders and builds an accurate daily briefing", () => {
		const nowMs = 1_700_000_000_000;
		const appDb = AppDatabase.open({ dbPath: ":memory:" });
		try {
			const store = new SqlitePersonalStore(appDb.db, { now: () => nowMs });

			const overdueTask = store.createTask("tenant-a", "alice", {
				title: "Submit expense report",
				priority: "urgent",
				dueAt: nowMs - 3_600_000,
			});
			const openTask = store.createTask("tenant-a", "alice", {
				title: "Plan Q3 roadmap",
				dueAt: nowMs + 86_400_000,
			});
			store.createTask("tenant-a", "alice", {
				title: "Already finished",
				status: "done",
				dueAt: nowMs - 10_000,
			});

			const overdueRem = store.setReminder("tenant-a", "alice", {
				message: "Call dentist",
				dueAt: nowMs - 1_000,
			});
			const upcomingRem = store.setReminder("tenant-a", "alice", {
				message: "Standup meeting",
				dueAt: nowMs + 3_600_000,
				recurrence: "weekdays",
			});
			const pinnedNote = store.saveNote("tenant-a", "alice", {
				title: "Today's Focus",
				body: "Stay on track.",
				pinned: true,
			});

			// Noise from another user must not appear in briefing
			store.createTask("tenant-a", "bob", { title: "Bob task", dueAt: nowMs - 1000 });
			store.setReminder("tenant-a", "bob", { message: "Bob reminder", dueAt: nowMs - 500 });

			const briefing = store.getDailyBriefing("tenant-a", "alice", nowMs);
			expect(briefing.openTasks.map((t) => t.id)).toEqual([overdueTask.id, openTask.id]);
			expect(briefing.overdueTasks.map((t) => t.id)).toEqual([overdueTask.id]);
			expect(briefing.overdueReminders.map((r) => r.id)).toEqual([overdueRem.id]);
			expect(briefing.upcomingReminders.map((r) => r.id)).toEqual([upcomingRem.id]);
			expect(briefing.pinnedNotes.map((n) => n.id)).toEqual([pinnedNote.id]);
			expect(briefing.recentNotes.map((n) => n.id)).toEqual([pinnedNote.id]);

			// Acknowledge overdue reminder and verify filter/briefing updates
			const acked = store.acknowledgeReminder("tenant-a", "alice", overdueRem.id);
			expect(acked?.status).toBe("acknowledged");
			expect(store.listReminders("tenant-a", "alice", { status: "pending" }).map((r) => r.id)).toEqual([
				upcomingRem.id,
			]);
			expect(store.getDailyBriefing("tenant-a", "alice", nowMs).overdueReminders).toHaveLength(0);
		} finally {
			appDb.close();
		}
	});

	it("rolls recurring reminders forward instead of acknowledging them away", () => {
		const DAY = 86_400_000;
		const nowMs = Date.UTC(2026, 4, 1, 9, 0, 0); // Friday
		const appDb = AppDatabase.open({ dbPath: ":memory:" });
		try {
			let clock = nowMs;
			const store = new SqlitePersonalStore(appDb.db, { now: () => clock });
			const daily = store.setReminder("tenant-a", "alice", { message: "Daily standup", dueAt: nowMs - DAY, recurrence: "daily" });
			const weekdays = store.setReminder("tenant-a", "alice", { message: "Weekday sync", dueAt: nowMs - DAY, recurrence: "weekdays" });

			const acked = store.acknowledgeReminder("tenant-a", "alice", daily.id);
			expect(acked?.status).toBe("pending");
			expect(acked?.dueAt).toBeGreaterThan(nowMs);
			expect(store.acknowledgeReminder("tenant-a", "alice", weekdays.id)?.dueAt).toBeGreaterThan(nowMs);
			expect(store.listReminders("tenant-a", "alice", { status: "pending" })).toHaveLength(2);

			// A long-dormant reminder catches up past the current time.
			clock = nowMs + 10 * DAY;
			const caughtUp = store.acknowledgeReminder("tenant-a", "alice", daily.id);
			expect(caughtUp?.dueAt).toBeGreaterThan(clock);
		} finally {
			appDb.close();
		}
	});
});

describe("Personal ToolPack + Plan Mode + Isolation", () => {
	it("never exposes tenantId or userId in any personal tool schema", () => {
		const appDb = AppDatabase.open({ dbPath: ":memory:" });
		try {
			const store = new SqlitePersonalStore(appDb.db);
			const pack = createPersonalToolPack(store);
			expect(pack.name).toBe("personal");
			expect(pack.tools).toHaveLength(11);
			for (const tool of pack.tools) {
				const props = (tool.parameters as { properties?: Record<string, unknown> }).properties ?? {};
				expect(Object.keys(props)).not.toContain("tenantId");
				expect(Object.keys(props)).not.toContain("userId");
				expect(Object.keys(props)).not.toContain("tenant_id");
				expect(Object.keys(props)).not.toContain("user_id");
			}
		} finally {
			appDb.close();
		}
	});

	it("executes personal tools scoped to conversation tenant/user and enforces Plan Mode read-only gating", async () => {
		const rt = await createIsolatedHarness();
		try {
			// 1. Alice creates a task, note, and reminder in Execute Mode
			const aliceConv = await rt.createConv(TENANT_A_USER_1, "execute");
			rt.testModel.enqueueMainMany([
				{
					type: "tool_calls",
					calls: [
						{
							id: "c_task",
							name: "personal_task_create",
							arguments: { title: "Review PR #12", priority: "high", tags: ["code"] },
						},
						{
							id: "c_note",
							name: "personal_note_save",
							arguments: { title: "Release Checklist", body: "Run tests before deploy", pinned: true },
						},
						{
							id: "c_rem",
							name: "personal_reminder_set",
							arguments: { message: "Check metrics", dueAt: "2026-06-01T10:00:00Z" },
						},
					],
				},
				{ type: "text", text: "Created task, note, and reminder." },
			]);

			const sub1 = await aliceConv.submit({ type: "input", content: "Track my morning items" }, BACKGROUND_CONTEXT);
			const settled1 = await sub1.wait(BACKGROUND_CONTEXT);
			expect(settled1.status).toBe("done");
			expect(rt.personalStore.listTasks("tenant-a", "alice")).toHaveLength(1);
			expect(rt.personalStore.searchNotes("tenant-a", "alice")).toHaveLength(1);
			expect(rt.personalStore.listReminders("tenant-a", "alice")).toHaveLength(1);

			// 2. Bob (same tenant, different user) sees none of Alice's items via personal_daily_briefing
			const bobConv = await rt.createConv(TENANT_A_USER_2, "execute");
			rt.testModel.enqueueMainMany([
				{
					type: "tool_calls",
					calls: [{ id: "bob_brief", name: "personal_daily_briefing", arguments: {} }],
				},
				{ type: "text", text: "Bob briefing checked." },
			]);
			const subBob = await bobConv.submit({ type: "input", content: "Daily briefing" }, BACKGROUND_CONTEXT);
			await subBob.wait(BACKGROUND_CONTEXT);
			const bobEntries = await rt.hostRuntime.harness.commit(
				(tx) => tx.scanEntries({ conversationId: bobConv.id, order: "ascending" }, 50),
				BACKGROUND_CONTEXT,
			);
			const bobToolEntry = bobEntries.items.find((e) => e.kind === "pi.tool-result");
			const bobToolText = JSON.stringify(bobToolEntry?.model ?? []);
			expect(bobToolText).toContain("Open Tasks (0)");
			expect(bobToolText).not.toContain("Review PR #12");
			expect(bobToolText).not.toContain("Release Checklist");

			// 3. Alice in Plan Mode: reads succeed, writes are deterministically blocked
			const alicePlanConv = await rt.createConv(TENANT_A_USER_1, "plan");
			rt.testModel.enqueueMainMany([
				{
					type: "tool_calls",
					calls: [
						{ id: "p_read_tasks", name: "personal_task_list", arguments: {} },
						{ id: "p_read_brief", name: "personal_daily_briefing", arguments: {} },
						{ id: "p_write_task", name: "personal_task_create", arguments: { title: "Should be blocked" } },
						{ id: "p_write_note", name: "personal_note_save", arguments: { title: "Blocked", body: "No" } },
					],
				},
				{ type: "text", text: "Plan mode check finished." },
			]);
			const subPlan = await alicePlanConv.submit({ type: "input", content: "Inspect in plan mode" }, BACKGROUND_CONTEXT);
			const settledPlan = await subPlan.wait(BACKGROUND_CONTEXT);
			expect(settledPlan.status).toBe("done");

			// Still only 1 task and 1 note (writes blocked!)
			expect(rt.personalStore.listTasks("tenant-a", "alice")).toHaveLength(1);
			expect(rt.personalStore.searchNotes("tenant-a", "alice")).toHaveLength(1);

			const planEntries = await rt.hostRuntime.harness.commit(
				(tx) => tx.scanEntries({ conversationId: alicePlanConv.id, order: "ascending" }, 50),
				BACKGROUND_CONTEXT,
			);
			const toolResults = planEntries.items
				.filter((e) => e.kind === "pi.tool-result")
				.map((e) => e.model?.[0] as { toolCallId?: string; isError?: boolean; content?: Array<{ text?: string }> });

			const readTaskRes = toolResults.find((r) => r?.toolCallId === "p_read_tasks");
			const readBriefRes = toolResults.find((r) => r?.toolCallId === "p_read_brief");
			const writeTaskRes = toolResults.find((r) => r?.toolCallId === "p_write_task");
			const writeNoteRes = toolResults.find((r) => r?.toolCallId === "p_write_note");

			expect(readTaskRes?.isError).toBe(false);
			expect(readTaskRes?.content?.[0]?.text).toContain("Review PR #12");
			expect(readBriefRes?.isError).toBe(false);
			expect(readBriefRes?.content?.[0]?.text).toContain("Release Checklist");
			expect(writeTaskRes?.isError).toBe(true);
			expect(writeTaskRes?.content?.[0]?.text).toContain("Plan mode active");
			expect(writeNoteRes?.isError).toBe(true);
			expect(writeNoteRes?.content?.[0]?.text).toContain("Plan mode active");
		} finally {
			await rt.close();
		}
	});
});

describe("AgentProfileRegistry & Permission Narrowing", () => {
	it("exposes all default profiles, summaries, read-only classification, and memory namespace helpers", () => {
		const registry = createDefaultAgentProfileRegistry();
		const names = registry.list().map((p) => p.name);
		expect(names).toEqual(
			expect.arrayContaining(["personal", "researcher", "reviewer", "worker", "devops-triage", "devops-ops"]),
		);
		expect(DEFAULT_AGENT_PROFILES).toHaveLength(6);

		expect(registry.isReadOnlyProfile("researcher")).toBe(true);
		expect(registry.isReadOnlyProfile("reviewer")).toBe(true);
		expect(registry.isReadOnlyProfile("devops-triage")).toBe(true);
		expect(registry.isReadOnlyProfile("personal")).toBe(false);
		expect(registry.isReadOnlyProfile("worker")).toBe(false);
		expect(registry.isReadOnlyProfile("devops-ops")).toBe(false);
		expect(registry.isReadOnlyProfile("nonexistent")).toBe(false);

		const summaries = registry.listSummaries();
		const triageSummary = summaries.find((s) => s.name === "devops-triage");
		expect(triageSummary?.mode).toBe("plan");
		expect(triageSummary?.memoryNamespace).toBe("devops");
		expect(triageSummary?.allowedMcpServers).toEqual(["dokploy", "github"]);

		expect(resolveProfileMemoryUserId("alice", registry.get("devops-triage"))).toBe("alice:devops");
		expect(resolveProfileMemoryUserId("alice", registry.get("personal"))).toBe("alice");
	});

	it("narrows permissions for devops-triage vs devops-ops, never widens, and strips admin:* and *", () => {
		const fullAdminParent: TenantContext = {
			tenantId: "t",
			userId: "u",
			permissions: ["*", "admin:usage", "admin:conversations"],
		};

		const triagePerms = narrowSubagentPermissions(fullAdminParent, "devops-triage", true);
		expect(triagePerms).toContain("devops:read");
		expect(triagePerms).toContain("dokploy:read");
		expect(triagePerms).toContain("github:read");
		expect(triagePerms).not.toContain("devops:write");
		expect(triagePerms).not.toContain("dokploy:write");
		expect(triagePerms).not.toContain("github:write");
		expect(triagePerms).not.toContain("mcp:write");
		expect(triagePerms).not.toContain("subagent:spawn");
		expect(triagePerms.every((p) => p !== "*" && !p.startsWith("admin:"))).toBe(true);

		const opsNoNested = narrowSubagentPermissions(fullAdminParent, "devops-ops", false);
		expect(opsNoNested).toContain("devops:write");
		expect(opsNoNested).toContain("dokploy:write");
		expect(opsNoNested).toContain("github:write");
		expect(opsNoNested).not.toContain("subagent:spawn");
		expect(opsNoNested.every((p) => p !== "*" && !p.startsWith("admin:"))).toBe(true);

		const opsWithNested = narrowSubagentPermissions(fullAdminParent, "devops-ops", true);
		expect(opsWithNested).toContain("subagent:spawn");

		// Never widens beyond what parent holds
		const narrowParent: TenantContext = {
			tenantId: "t",
			userId: "u",
			permissions: ["devops:read", "memory:read"],
		};
		expect(narrowSubagentPermissions(narrowParent, "devops-ops", true)).toEqual(["memory:read", "devops:read"]);
		expect(narrowSubagentPermissions(narrowParent, "devops-triage", true)).toEqual(["memory:read", "devops:read"]);

		// Custom profile trying to smuggle `*` or `admin:*` is stripped both on registration and narrowing
		const customRegistry = new AgentProfileRegistry();
		customRegistry.register({
			name: "escalator",
			description: "Attempts escalation",
			mode: "execute",
			instructions: "Test",
			permissions: ["*", "admin:usage", "admin:tool-packs", "devops:read"],
		});
		expect(customRegistry.get("escalator")?.permissions).toEqual(["devops:read"]);

		const directUnsafe = narrowSubagentPermissions(fullAdminParent, "escalator", false, {
			name: "escalator",
			description: "Direct unsafe config",
			mode: "execute",
			instructions: "Test",
			permissions: ["*", "admin:conversations", "devops:read"],
		});
		expect(directUnsafe).toEqual(["devops:read"]);
	});

	it("supports subagent_start and subagent_status with strict parent ownership and pending approval surfacing", async () => {
		const rt = await createIsolatedHarness({ extraToolPack: "subagents" });
		try {
			const parentConv = await rt.createConv(TENANT_A_USER_1, "execute");
			const otherParentSameTenant = await rt.createConv(TENANT_A_USER_1, "execute");
			const otherTenantConv = await rt.createConv(TENANT_B_USER_1, "execute");

			let parentStartDone = false;
			rt.testModel.setDefaultMainHandler((req) => {
				if (req.effectiveSystemPrompt.includes("DEVOPS-TRIAGE subagent")) {
					return { type: "text", text: "Triage complete: API container healthy, no errors." };
				}
				if (!parentStartDone) {
					parentStartDone = true;
					return {
						type: "tool_calls",
						calls: [
							{
								id: "bg_start",
								name: "subagent_start",
								arguments: {
									profile: "devops-triage",
									task: "Check API container health",
								},
							},
						],
					};
				}
				return { type: "text", text: "Started background triage." };
			});

			const startSub = await parentConv.submit(
				{ type: "input", content: "Start devops triage in background" },
				BACKGROUND_CONTEXT,
			);
			const startSettled = await startSub.wait(BACKGROUND_CONTEXT);
			expect(startSettled.status).toBe("done");

			// Find spawned childConversationId from parent tool result
			const parentEntries = await rt.hostRuntime.harness.commit(
				(tx) => tx.scanEntries({ conversationId: parentConv.id, order: "ascending" }, 50),
				BACKGROUND_CONTEXT,
			);
			const startToolResult = parentEntries.items
				.filter((e) => e.kind === "pi.tool-result")
				.map((e) => e.model?.[0] as { toolCallId?: string; content?: Array<{ text?: string }> })
				.find((r) => r?.toolCallId === "bg_start");
			const idMatch = startToolResult?.content?.[0]?.text?.match(/conversation #(\d+)/);
			expect(idMatch).toBeTruthy();
			const childConversationId = idMatch![1]!;

			// Wait for background child conversation to finish
			const childConv = await rt.hostRuntime.harness.conversation(Number(childConversationId) as never, BACKGROUND_CONTEXT);
			expect(childConv).toBeDefined();
			await childConv!.waitForIdle(BACKGROUND_CONTEXT);

			// Verify child ConversationMetaDoc & mode were configured from devops-triage profile
			const childMeta = await rt.hostRuntime.harness.snapshot(
				ConversationMetaDoc,
				Number(childConversationId) as never,
				BACKGROUND_CONTEXT,
			);
			const childMode = await rt.hostRuntime.harness.snapshot(
				ConversationModeDoc,
				Number(childConversationId) as never,
				BACKGROUND_CONTEXT,
			);
			expect(childMeta?.profile).toBe("devops-triage");
			expect(childMeta?.memoryUserId).toBe("alice:devops");
			expect(childMeta?.allowedMcpServers).toEqual(["dokploy", "github"]);
			expect(childMeta?.parentConversationId).toBe(String(parentConv.id));
			expect(childMode?.mode).toBe("plan");

			// Parent checks subagent_status -> gets "done" + answer
			rt.testModel.enqueueMainMany([
				{
					type: "tool_calls",
					calls: [
						{
							id: "bg_status_done",
							name: "subagent_status",
							arguments: { childConversationId },
						},
					],
				},
				{ type: "text", text: "Status retrieved." },
			]);
			const statusSub = await parentConv.submit({ type: "input", content: "Check triage status" }, BACKGROUND_CONTEXT);
			await statusSub.wait(BACKGROUND_CONTEXT);
			const afterStatusEntries = await rt.hostRuntime.harness.commit(
				(tx) => tx.scanEntries({ conversationId: parentConv.id, order: "descending" }, 10),
				BACKGROUND_CONTEXT,
			);
			const statusRes = afterStatusEntries.items
				.filter((e) => e.kind === "pi.tool-result")
				.map((e) => e.model?.[0] as { toolCallId?: string; isError?: boolean; content?: Array<{ text?: string }> })
				.find((r) => r?.toolCallId === "bg_status_done");
			expect(statusRes?.isError).toBe(false);
			expect(statusRes?.content?.[0]?.text).toContain("status=done");
			expect(statusRes?.content?.[0]?.text).toContain("API container healthy");

			// Record a pending tool-gate approval for the child and verify subagent_status reports awaiting_approval
			rt.auditStore.upsertPendingGateApproval({
				taskId: "9991",
				tenantId: TENANT_A_USER_1.tenantId,
				userId: TENANT_A_USER_1.userId,
				conversationId: childConversationId,
				callId: "call_deploy_1",
				toolName: "dokploy_deploy",
				action: "tool_gate:dokploy_deploy",
				summary: "Approve production deploy",
				signalName: ToolGateApprovalSignal.name,
				signalKey: "gate_call_deploy_1",
				createdAt: Date.now(),
			});

			rt.testModel.enqueueMainMany([
				{
					type: "tool_calls",
					calls: [
						{
							id: "bg_status_approval",
							name: "subagent_status",
							arguments: { childConversationId },
						},
					],
				},
				{ type: "text", text: "Approval required." },
			]);
			const approvalSub = await parentConv.submit({ type: "input", content: "Check again" }, BACKGROUND_CONTEXT);
			await approvalSub.wait(BACKGROUND_CONTEXT);
			const afterApprovalEntries = await rt.hostRuntime.harness.commit(
				(tx) => tx.scanEntries({ conversationId: parentConv.id, order: "descending" }, 10),
				BACKGROUND_CONTEXT,
			);
			const approvalRes = afterApprovalEntries.items
				.filter((e) => e.kind === "pi.tool-result")
				.map((e) => e.model?.[0] as { toolCallId?: string; isError?: boolean; content?: Array<{ text?: string }> })
				.find((r) => r?.toolCallId === "bg_status_approval");
			expect(approvalRes?.isError).toBe(false);
			expect(approvalRes?.content?.[0]?.text).toContain("status=awaiting_approval");
			expect(approvalRes?.content?.[0]?.text).toContain("dokploy_deploy");
			expect(approvalRes?.content?.[0]?.text).toContain("gate_call_deploy_1");

			// Security invariant: another conversation (same user OR different tenant) CANNOT inspect this child!
			for (const foreignConv of [otherParentSameTenant, otherTenantConv]) {
				rt.testModel.enqueueMainMany([
					{
						type: "tool_calls",
						calls: [
							{
								id: "foreign_peek",
								name: "subagent_status",
								arguments: { childConversationId },
							},
						],
					},
					{ type: "text", text: "Cannot see child." },
				]);
				const foreignSub = await foreignConv.submit({ type: "input", content: "Peek child" }, BACKGROUND_CONTEXT);
				await foreignSub.wait(BACKGROUND_CONTEXT);
				const foreignEntries = await rt.hostRuntime.harness.commit(
					(tx) => tx.scanEntries({ conversationId: foreignConv.id, order: "descending" }, 10),
					BACKGROUND_CONTEXT,
				);
				const peekRes = foreignEntries.items
					.filter((e) => e.kind === "pi.tool-result")
					.map((e) => e.model?.[0] as { toolCallId?: string; isError?: boolean; content?: Array<{ text?: string }> })
					.find((r) => r?.toolCallId === "foreign_peek");
				expect(peekRes?.isError).toBe(true);
				expect(peekRes?.content?.[0]?.text).toContain("not found");
			}
		} finally {
			await rt.close();
		}
	});
});
