import type { AgentProfileSummary, ConversationMode, ModelSpec } from "../contracts/harness-port.js";

/**
 * Agent & Subagent Profile definitions and registry.
 *
 * Profiles provide least-privilege isolation across roles (personal assistant,
 * read-only researcher/reviewer/devops-triage, bounded worker/devops-ops) by
 * combining mode, instructions, tool packs, MCP allowlists, narrowed permissions,
 * filtered skill tags, and optional memory namespaces.
 */

export interface AgentProfileConfig {
	readonly name: string;
	readonly description: string;
	readonly mode: ConversationMode;
	readonly instructions: string;
	readonly model?: ModelSpec;
	readonly maxTurns?: number;
	readonly timeoutMs?: number;
	/** Tool pack allowlist; `undefined` inherits parent/global selection. */
	readonly allowedToolPacks?: readonly string[];
	/** MCP server allowlist; `undefined` inherits, `[]` disables all MCP servers. */
	readonly allowedMcpServers?: readonly string[];
	/**
	 * Permission cap narrowed against the parent/caller context.
	 * NEVER widens permissions and NEVER grants `*` or `admin:*`.
	 */
	readonly permissions?: readonly string[];
	/** Optional skill tag filter used when freezing `skills_index` for this profile. */
	readonly skillTags?: readonly string[];
	/** Optional memory namespace (scopes child memory `userId` as `${userId}:${memoryNamespace}`). */
	readonly memoryNamespace?: string;
	/** Whether this profile may be spawned via `subagent_delegate` / `subagent_start` (default true). */
	readonly allowSubagentDelegation?: boolean;
}

export const DEFAULT_AGENT_PROFILES: readonly AgentProfileConfig[] = [
	{
		name: "personal",
		description: "Primary personal assistant for tasks, notes, reminders, memory, and orchestrating specialist subagents.",
		mode: "execute",
		instructions: [
			"You are a focused, proactive personal assistant.",
			"Use your personal tools (tasks, notes, reminders, daily briefing) and memory tools directly to organize the user's day.",
			"For VPS, Docker, Dokploy, or GitHub DevOps work, do NOT attempt infrastructure commands yourself:",
			"- Delegate read-only investigation, log checks, and diagnostics to the `devops-triage` subagent (`subagent_delegate`).",
			"- Delegate deployments, restarts, rollbacks, or repo/server mutations to the `devops-ops` subagent (use `subagent_start` for long-running or approval-gated operations, and `subagent_status` to check progress or pending approvals).",
			"Keep responses crisp, concrete, and organized.",
		].join("\n"),
		allowedToolPacks: ["memory", "artifact", "planning", "subagents", "personal"],
		allowedMcpServers: [],
		skillTags: ["personal", "productivity"],
		allowSubagentDelegation: true,
	},
	{
		name: "researcher",
		description: "Focused read-only fact gathering and evidence synthesis.",
		mode: "plan",
		instructions: [
			"You are a focused, read-only RESEARCHER subagent.",
			"Gather facts accurately using only read tools (memory_search, domain_lookup_record, artifact_read, skill_read).",
			"Do NOT attempt mutations. Return a concise, factual brief citing exact IDs and observations.",
		].join("\n"),
		permissions: [
			"memory:read",
			"artifacts:read",
			"skills:read",
			"files:read",
			"domain:read",
			"mcp:read",
		],
		allowSubagentDelegation: true,
	},
	{
		name: "reviewer",
		description: "Independent, skeptical read-only verifier (Builder-Verifier split).",
		mode: "plan",
		instructions: [
			"You are an independent, skeptical REVIEWER subagent (Builder-Verifier split).",
			"Verify claims, plans, or outputs strictly against observable tool evidence.",
			"Flag unsupported assertions, missing edge cases, safety risks, or incomplete plan steps.",
			"Do NOT attempt mutations. Be direct, concrete, and concise.",
		].join("\n"),
		permissions: [
			"memory:read",
			"artifacts:read",
			"skills:read",
			"files:read",
			"domain:read",
			"mcp:read",
		],
		allowSubagentDelegation: true,
	},
	{
		name: "worker",
		description: "Bounded execution subagent for a single delegated subtask.",
		mode: "execute",
		instructions: [
			"You are a bounded WORKER subagent executing a single delegated subtask.",
			"Stay strictly within the delegated scope, verify your work, and return a concise summary of results and any errors.",
		].join("\n"),
		allowSubagentDelegation: true,
	},
	{
		name: "devops-triage",
		description: "Read-only DevOps analyst for VPS, Dokploy, and GitHub diagnostics without mutating infrastructure.",
		mode: "plan",
		instructions: [
			"You are a read-only DEVOPS-TRIAGE subagent investigating VPS hosts, Dokploy services, and GitHub repositories.",
			"Inspect logs, service status, deployment history, issues, and PRs strictly with read-only tools.",
			"Do NOT attempt any mutations, restarts, or deployments.",
			"Return a concise diagnostic brief citing exact service names, IDs, log snippets, root-cause hypotheses, and recommended remediation steps for `devops-ops`.",
		].join("\n"),
		allowedToolPacks: ["planning", "artifact", "file-search", "memory", "vps-ssh", "github", "dokploy"],
		allowedMcpServers: ["dokploy", "github"],
		permissions: [
			"memory:read",
			"artifacts:read",
			"skills:read",
			"files:read",
			"devops:read",
			"github:read",
			"dokploy:read",
			"mcp:read",
			"advisor:consult",
		],
		maxTurns: 14,
		timeoutMs: 300_000,
		skillTags: ["devops", "triage", "dokploy", "github", "vps"],
		memoryNamespace: "devops",
		allowSubagentDelegation: true,
	},
	{
		name: "devops-ops",
		description: "Approval-gated DevOps operator for bounded deployments, restarts, and VPS/Dokploy/GitHub remediation.",
		mode: "execute",
		instructions: [
			"You are a disciplined, approval-gated DEVOPS-OPS subagent executing bounded infrastructure and repository operations.",
			"Inspect current state before making changes, keep actions minimal and reversible, and respect human approval gates.",
			"After any deployment, restart, or configuration change, verify service health and report concrete outcomes, IDs, and any remaining risks.",
		].join("\n"),
		allowedToolPacks: ["planning", "artifact", "file-search", "memory", "subagents", "vps-ssh", "github", "dokploy"],
		allowedMcpServers: ["dokploy", "github"],
		permissions: [
			"memory:read",
			"memory:write",
			"artifacts:read",
			"skills:read",
			"files:read",
			"devops:read",
			"devops:write",
			"github:read",
			"github:write",
			"dokploy:read",
			"dokploy:write",
			"mcp:read",
			"mcp:write",
			"subagent:spawn",
			"advisor:consult",
		],
		maxTurns: 18,
		timeoutMs: 900_000,
		skillTags: ["devops", "triage", "dokploy", "github", "vps"],
		memoryNamespace: "devops",
		allowSubagentDelegation: true,
	},
];

function sanitizeProfilePermissions(permissions?: readonly string[]): readonly string[] | undefined {
	if (permissions === undefined) return undefined;
	const seen = new Set<string>();
	const safe: string[] = [];
	for (const raw of permissions) {
		const perm = raw.trim();
		if (!perm || perm === "*" || perm.startsWith("admin:")) continue;
		if (seen.has(perm)) continue;
		seen.add(perm);
		safe.push(perm);
	}
	return safe;
}

/**
 * Resolves the effective memory `userId` for a profile (isolated namespace when `memoryNamespace` is set).
 */
export function resolveProfileMemoryUserId(
	userId: string,
	profile?: Pick<AgentProfileConfig, "memoryNamespace">,
): string {
	const ns = profile?.memoryNamespace?.trim();
	// Encode both parts so a `:` inside a userId or namespace can never alias another namespace.
	return ns ? `${encodeURIComponent(userId)}:${encodeURIComponent(ns)}` : userId;
}

/**
 * Registry of named agent/subagent profiles.
 * Strips `*` and `admin:*` defensively on registration so no profile can escalate privileges.
 */
export class AgentProfileRegistry {
	private readonly profiles = new Map<string, AgentProfileConfig>();

	constructor(initial: readonly AgentProfileConfig[] = []) {
		for (const profile of initial) {
			this.register(profile);
		}
	}

	register(profile: AgentProfileConfig): void {
		const name = profile.name.trim();
		if (!name) {
			throw new Error("AgentProfileConfig.name must be a non-empty string");
		}
		const safePermissions = sanitizeProfilePermissions(profile.permissions);
		this.profiles.set(name, {
			...profile,
			name,
			...(safePermissions !== undefined ? { permissions: safePermissions } : {}),
			...(profile.allowedToolPacks !== undefined ? { allowedToolPacks: [...profile.allowedToolPacks] } : {}),
			...(profile.allowedMcpServers !== undefined ? { allowedMcpServers: [...profile.allowedMcpServers] } : {}),
			...(profile.skillTags !== undefined ? { skillTags: [...profile.skillTags] } : {}),
		});
	}

	get(name: string): AgentProfileConfig | undefined {
		return this.profiles.get(name);
	}

	has(name: string): boolean {
		return this.profiles.has(name);
	}

	list(): AgentProfileConfig[] {
		return Array.from(this.profiles.values());
	}

	listSummaries(): AgentProfileSummary[] {
		return this.list().map((p) => ({
			name: p.name,
			description: p.description,
			mode: p.mode,
			allowedToolPacks: p.allowedToolPacks ? [...p.allowedToolPacks] : [],
			...(p.allowedMcpServers !== undefined ? { allowedMcpServers: [...p.allowedMcpServers] } : {}),
			...(p.maxTurns !== undefined ? { maxTurns: p.maxTurns } : {}),
			...(p.timeoutMs !== undefined ? { timeoutMs: p.timeoutMs } : {}),
			...(p.memoryNamespace !== undefined ? { memoryNamespace: p.memoryNamespace } : {}),
		}));
	}

	isReadOnlyProfile(name: string): boolean {
		return this.profiles.get(name)?.mode === "plan";
	}
}

export interface DefaultAgentProfileRegistryOptions {
	/** Additional or replacement profiles registered on top of `DEFAULT_AGENT_PROFILES`. */
	readonly extraProfiles?: readonly AgentProfileConfig[];
	/** Partial per-profile overrides keyed by profile name (e.g. custom model or timeoutMs). */
	readonly overrides?: Readonly<Record<string, Partial<Omit<AgentProfileConfig, "name">>>>;
}

export function createDefaultAgentProfileRegistry(
	options?: DefaultAgentProfileRegistryOptions,
): AgentProfileRegistry {
	const registry = new AgentProfileRegistry(DEFAULT_AGENT_PROFILES);
	if (options?.overrides) {
		for (const [name, patch] of Object.entries(options.overrides)) {
			const existing = registry.get(name);
			if (existing) {
				registry.register({ ...existing, ...patch, name: existing.name });
			}
		}
	}
	for (const extra of options?.extraProfiles ?? []) {
		registry.register(extra);
	}
	return registry;
}
