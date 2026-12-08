import type { ToolExecutionResult } from "@earendil-works/pi-durable";
import { bool, int, obj, oneOf, opt, str } from "@earendil-works/pi-schema";
import type { ToolPackDefinition } from "../harness/registry.js";
import { readBoundedText } from "../mcp/mcp-client.js";
import { createTenantScopedTool, defineToolPack } from "./tool-pack.js";

/**
 * Zero-dependency GitHub REST API ToolPack built on Node 22's `fetch`.
 *
 * Security invariants:
 * - Bearer token stays inside closure and is never logged or echoed in tool results/errors.
 * - `redirect: "error"` prevents credential leakage across HTTP redirects.
 * - Bounded response reading prevents unbounded memory consumption.
 * - Optional `allowedRepos` allowlist strictly fences every repo read/write/search.
 * - `github_create_branch_and_commit` and `github_open_pr` deterministically refuse direct
 *   writes/PR heads targeting `main`, `master`, or the repository's default branch.
 */

export interface GitHubToolPackOptions {
	/** GitHub personal access token or GitHub App installation token. Never logged or exposed. */
	readonly token: string;
	/** GitHub REST API base URL (default `"https://api.github.com"`). */
	readonly apiBaseUrl?: string;
	/** Default repository owner when omitted by tool calls. */
	readonly defaultOwner?: string;
	/** Optional strict allowlist of `"owner/repo"` slugs (case-insensitive). */
	readonly allowedRepos?: readonly string[];
	/** Per-request timeout in milliseconds (default 30_000). */
	readonly timeoutMs?: number;
	/** Max response bytes read per HTTP request (default 2MB). */
	readonly maxResponseBytes?: number;
	/** Injectable `fetch` implementation for tests. */
	readonly fetchImpl?: typeof fetch;
}

export const GITHUB_READ_ONLY_TOOLS = [
	"github_repo_overview",
	"github_read_file",
	"github_search_code",
	"github_list_workflow_runs",
	"github_workflow_jobs",
	"github_get_pr",
	"github_list_issues",
] as const;

export const GITHUB_TOOL_PERMISSIONS: Readonly<Record<string, string>> = {
	github_repo_overview: "github:read",
	github_read_file: "github:read",
	github_search_code: "github:read",
	github_list_workflow_runs: "github:read",
	github_workflow_jobs: "github:read",
	github_get_pr: "github:read",
	github_list_issues: "github:read",
	github_create_branch_and_commit: "github:write",
	github_open_pr: "github:write",
	github_comment: "github:write",
	github_rerun_workflow: "github:write",
};

const DEFAULT_API_BASE_URL = "https://api.github.com";
const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_MAX_RESPONSE_BYTES = 2 * 1024 * 1024;
const SAFE_SLUG = /^[a-zA-Z0-9._-]{1,100}$/;
const SAFE_BRANCH = /^[a-zA-Z0-9][a-zA-Z0-9._/-]{0,199}$/;
const PROTECTED_BRANCH_NAMES = new Set(["main", "master"]);

function validateApiBaseUrl(raw: string): string {
	let parsed: URL;
	try {
		parsed = new URL(raw);
	} catch {
		throw new Error(`Invalid GitHub API base URL "${raw}"`);
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
		throw new Error(`Unsupported GitHub API protocol "${parsed.protocol}"; expected http: or https:`);
	}
	return parsed.toString().replace(/\/+$/, "");
}

function normalizeBranchName(raw: string): string {
	return raw.trim().replace(/^refs\/heads\//i, "");
}

function validateBranchName(raw: string): { readonly ok: true; readonly branch: string } | { readonly ok: false; readonly error: string } {
	const branch = normalizeBranchName(raw);
	if (!branch || !SAFE_BRANCH.test(branch) || branch.includes("..") || branch.endsWith("/") || branch.endsWith(".lock")) {
		return { ok: false, error: `Invalid git branch name "${raw}".` };
	}
	return { ok: true, branch };
}

function encodeRepoPath(filePath: string): { readonly ok: true; readonly encoded: string; readonly clean: string } | { readonly ok: false; readonly error: string } {
	const trimmed = filePath.trim().replace(/^\/+/, "").replace(/\/+$/, "");
	if (trimmed.length === 0) {
		return { ok: true, encoded: "", clean: "" };
	}
	const segments = trimmed.split("/");
	for (const seg of segments) {
		if (!seg || seg === "." || seg === ".." || seg.includes("\0")) {
			return { ok: false, error: `Invalid repository file path "${filePath}".` };
		}
	}
	return {
		ok: true,
		encoded: segments.map((s) => encodeURIComponent(s)).join("/"),
		clean: segments.join("/"),
	};
}

interface ResolvedRepo {
	readonly owner: string;
	readonly repo: string;
	readonly slug: string;
}

class GitHubHttpError extends Error {
	readonly status: number;
	constructor(status: number, message: string) {
		super(message);
		this.name = "GitHubHttpError";
		this.status = status;
	}
}

interface GitHubClient {
	resolveRepo(ownerArg: string | undefined, repoArg: string): { readonly ok: true; readonly value: ResolvedRepo } | { readonly ok: false; readonly error: string };
	requestJson<T>(
		path: string,
		options?: { readonly method?: string; readonly body?: unknown; readonly signal?: AbortSignal },
	): Promise<T>;
	readonly allowedRepos: readonly string[] | undefined;
}

function createGitHubClient(options: GitHubToolPackOptions): GitHubClient {
	const token = options.token.trim();
	if (!token) {
		throw new Error("GitHubToolPackOptions.token must be a non-empty string");
	}
	const apiBaseUrl = validateApiBaseUrl(options.apiBaseUrl ?? DEFAULT_API_BASE_URL);
	const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
	const maxResponseBytes = options.maxResponseBytes ?? DEFAULT_MAX_RESPONSE_BYTES;
	const fetchImpl = options.fetchImpl ?? fetch;
	const allowedSet =
		options.allowedRepos !== undefined
			? new Set(options.allowedRepos.map((entry) => entry.trim().toLowerCase()).filter(Boolean))
			: undefined;

	const resolveRepo = (
		ownerArg: string | undefined,
		repoArg: string,
	): { readonly ok: true; readonly value: ResolvedRepo } | { readonly ok: false; readonly error: string } => {
		let owner = ownerArg?.trim() || options.defaultOwner?.trim() || "";
		let repo = repoArg.trim();
		if (!owner && repo.includes("/")) {
			const parts = repo.split("/");
			if (parts.length === 2) {
				owner = parts[0]!.trim();
				repo = parts[1]!.trim();
			}
		}
		if (!owner || !SAFE_SLUG.test(owner)) {
			return { ok: false, error: `Missing or invalid repository owner "${ownerArg ?? ""}".` };
		}
		if (!repo || !SAFE_SLUG.test(repo)) {
			return { ok: false, error: `Missing or invalid repository name "${repoArg}".` };
		}
		const slug = `${owner}/${repo}`;
		if (allowedSet !== undefined && !allowedSet.has(slug.toLowerCase())) {
			return {
				ok: false,
				error: `Repository "${slug}" is not permitted by allowedRepos policy.`,
			};
		}
		return { ok: true, value: { owner, repo, slug } };
	};

	const requestJson = async <T>(
		path: string,
		reqOptions?: { readonly method?: string; readonly body?: unknown; readonly signal?: AbortSignal },
	): Promise<T> => {
		const controller = new AbortController();
		const timer = setTimeout(() => controller.abort(new Error(`GitHub API request timed out after ${timeoutMs}ms`)), timeoutMs);
		timer.unref?.();

		const signal = reqOptions?.signal;
		const onAbort = () => controller.abort(signal?.reason);
		if (signal) {
			if (signal.aborted) {
				clearTimeout(timer);
				throw signal.reason instanceof Error ? signal.reason : new Error("GitHub API request aborted");
			}
			signal.addEventListener("abort", onAbort, { once: true });
		}

		try {
			const url = `${apiBaseUrl}${path.startsWith("/") ? path : `/${path}`}`;
			const method = reqOptions?.method ?? "GET";
			const res = await fetchImpl(url, {
				method,
				headers: {
					authorization: `Bearer ${token}`,
					accept: "application/vnd.github+json",
					"x-github-api-version": "2022-11-28",
					"user-agent": "helios-piharness",
					...(reqOptions?.body !== undefined ? { "content-type": "application/json" } : {}),
				},
				...(reqOptions?.body !== undefined ? { body: JSON.stringify(reqOptions.body) } : {}),
				signal: controller.signal,
				redirect: "error",
			});

			const rawText = await readBoundedText(res, maxResponseBytes);
			if (!res.ok) {
				let detail = res.statusText || "request failed";
				if (rawText) {
					try {
						const parsed = JSON.parse(rawText) as { message?: unknown };
						if (typeof parsed.message === "string" && parsed.message.trim()) {
							detail = parsed.message.trim().slice(0, 240);
						}
					} catch {
						detail = rawText.slice(0, 240);
					}
				}
				throw new GitHubHttpError(res.status, `GitHub API HTTP ${res.status}: ${detail}`);
			}

			if (!rawText.trim()) {
				return undefined as T;
			}
			return JSON.parse(rawText) as T;
		} finally {
			clearTimeout(timer);
			signal?.removeEventListener("abort", onAbort);
		}
	};

	return { resolveRepo, requestJson, allowedRepos: options.allowedRepos };
}

function errorText(prefix: string, error: unknown): string {
	return `${prefix}: ${error instanceof Error ? error.message : String(error)}`;
}

// ── Schemas ───────────────────────────────────────────────────────────────────────────────────────────────

const RepoOverviewParams = obj({
	owner: opt(str({ description: "Repository owner/org (uses defaultOwner if configured)." })),
	repo: str({ description: "Repository name (or `owner/repo` if owner is omitted)." }),
});

const ReadFileParams = obj({
	owner: opt(str({ description: "Repository owner/org (uses defaultOwner if configured)." })),
	repo: str({ description: "Repository name." }),
	path: str({ description: "File or directory path inside the repository (use empty string for repo root)." }),
	ref: opt(str({ description: "Optional git branch, tag, or commit SHA." })),
});

const SearchCodeParams = obj({
	query: str({ description: "GitHub code search query string." }),
	owner: opt(str({ description: "Optional repository owner/org to narrow search." })),
	repo: opt(str({ description: "Optional repository name to narrow search." })),
	limit: opt(int({ minimum: 1, maximum: 30, description: "Max results to return (1-30, default 10)." })),
});

const ListWorkflowRunsParams = obj({
	owner: opt(str({ description: "Repository owner/org." })),
	repo: str({ description: "Repository name." }),
	branch: opt(str({ description: "Optional branch name filter." })),
	status: opt(str({ description: "Optional run status/conclusion filter (e.g. queued, in_progress, completed, failure)." })),
	limit: opt(int({ minimum: 1, maximum: 30, description: "Max workflow runs to return (1-30, default 10)." })),
});

const WorkflowJobsParams = obj({
	owner: opt(str({ description: "Repository owner/org." })),
	repo: str({ description: "Repository name." }),
	runId: int({ minimum: 1, description: "GitHub Actions workflow run ID." }),
});

const GetPrParams = obj({
	owner: opt(str({ description: "Repository owner/org." })),
	repo: str({ description: "Repository name." }),
	pullNumber: int({ minimum: 1, description: "Pull request number." }),
});

const ListIssuesParams = obj({
	owner: opt(str({ description: "Repository owner/org." })),
	repo: str({ description: "Repository name." }),
	state: opt(oneOf(["open", "closed", "all"], { description: "Issue state filter (default open)." })),
	limit: opt(int({ minimum: 1, maximum: 50, description: "Max issues to return (1-50, default 20)." })),
});

const CreateBranchAndCommitParams = obj({
	owner: opt(str({ description: "Repository owner/org." })),
	repo: str({ description: "Repository name." }),
	baseBranch: opt(str({ description: "Base branch to branch from (defaults to the repo's default branch)." })),
	newBranch: str({ description: "New feature/fix branch name. NEVER main, master, or the default branch." }),
	filePath: str({ description: "Repository file path to create or update." }),
	content: str({ description: "Full UTF-8 file contents to commit." }),
	commitMessage: str({ description: "Git commit message." }),
});

const OpenPrParams = obj({
	owner: opt(str({ description: "Repository owner/org." })),
	repo: str({ description: "Repository name." }),
	title: str({ description: "Pull request title." }),
	body: str({ description: "Pull request description in Markdown." }),
	head: str({ description: "Source branch containing the changes (must NOT be main/master or equal to base)." }),
	base: opt(str({ description: "Target branch to merge into (defaults to the repo's default branch)." })),
	draft: opt(bool({ description: "Open as a draft pull request (default false)." })),
});

const CommentParams = obj({
	owner: opt(str({ description: "Repository owner/org." })),
	repo: str({ description: "Repository name." }),
	issueNumber: int({ minimum: 1, description: "Issue or pull request number." }),
	body: str({ description: "Markdown comment text." }),
});

const RerunWorkflowParams = obj({
	owner: opt(str({ description: "Repository owner/org." })),
	repo: str({ description: "Repository name." }),
	runId: int({ minimum: 1, description: "GitHub Actions workflow run ID to re-run." }),
	failedOnly: opt(bool({ description: "If true, re-run only failed jobs instead of the entire workflow (default false)." })),
});

// ── ToolPack ──────────────────────────────────────────────────────────────────────────────────────────────

export function createGitHubToolPack(options: GitHubToolPackOptions): ToolPackDefinition {
	const client = createGitHubClient(options);

	const repoOverviewTool = createTenantScopedTool({
		name: "github_repo_overview",
		description: "Fetch repository metadata, default branch, recent 10 commits, and open pull request count. Replay-safe.",
		parameters: RepoOverviewParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context) => {
			const resolved = client.resolveRepo(args.owner, args.repo);
			if (!resolved.ok) {
				return { isError: true, output: [{ type: "text", text: resolved.error }] };
			}
			const { owner, repo, slug } = resolved.value;
			try {
				const [repoInfo, commits, openPulls] = await Promise.all([
					client.requestJson<{
						full_name?: string;
						description?: string | null;
						default_branch?: string;
						private?: boolean;
						language?: string | null;
						open_issues_count?: number;
						pushed_at?: string;
						html_url?: string;
					}>(`/repos/${owner}/${repo}`, { signal: context.abortSignal }),
					client.requestJson<
						Array<{
							sha?: string;
							commit?: { message?: string; author?: { name?: string; date?: string } };
						}>
					>(`/repos/${owner}/${repo}/commits?per_page=10`, { signal: context.abortSignal }),
					client.requestJson<Array<{ number?: number; title?: string }>>(
						`/repos/${owner}/${repo}/pulls?state=open&per_page=30`,
						{ signal: context.abortSignal },
					),
				]);

				const commitLines = (Array.isArray(commits) ? commits : []).slice(0, 10).map((c) => {
					const shortSha = (c.sha ?? "").slice(0, 7);
					const firstLine = (c.commit?.message ?? "").split(/\r?\n/)[0] ?? "";
					const author = c.commit?.author?.name ?? "unknown";
					const date = c.commit?.author?.date ?? "";
					return `- ${shortSha} ${firstLine} (${author}${date ? `, ${date}` : ""})`;
				});

				const openPrCount = Array.isArray(openPulls) ? openPulls.length : 0;
				const lines = [
					`Repository: ${repoInfo.full_name ?? slug}`,
					`Default branch: ${repoInfo.default_branch ?? "unknown"}`,
					`Visibility: ${repoInfo.private ? "private" : "public"} | Language: ${repoInfo.language ?? "n/a"}`,
					`Open PRs: ${openPrCount}${openPrCount >= 30 ? "+" : ""} | Open issues+PRs: ${repoInfo.open_issues_count ?? 0}`,
					...(repoInfo.description ? [`Description: ${repoInfo.description}`] : []),
					...(repoInfo.pushed_at ? [`Last push: ${repoInfo.pushed_at}`] : []),
					...(repoInfo.html_url ? [`URL: ${repoInfo.html_url}`] : []),
					"",
					"Recent commits:",
					...(commitLines.length > 0 ? commitLines : ["(none)"]),
				];
				return {
					output: [{ type: "text", text: lines.join("\n") }],
					details: {
						repo: slug,
						defaultBranch: repoInfo.default_branch ?? "",
						openPrCount,
					},
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("github_repo_overview failed", error) }] };
			}
		},
	});

	const readFileTool = createTenantScopedTool({
		name: "github_read_file",
		description: "Read a file (decoded from base64) or list directory entries in a GitHub repository. Replay-safe.",
		parameters: ReadFileParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context): Promise<ToolExecutionResult> => {
			const resolved = client.resolveRepo(args.owner, args.repo);
			if (!resolved.ok) {
				return { isError: true, output: [{ type: "text", text: resolved.error }] };
			}
			const pathCheck = encodeRepoPath(args.path);
			if (!pathCheck.ok) {
				return { isError: true, output: [{ type: "text", text: pathCheck.error }] };
			}
			const { owner, repo, slug } = resolved.value;
			const refQuery = args.ref?.trim() ? `?ref=${encodeURIComponent(args.ref.trim())}` : "";
			const contentPath = pathCheck.encoded ? `/${pathCheck.encoded}` : "";

			try {
				const payload = await client.requestJson<
					| Array<{ name?: string; type?: string; size?: number; path?: string }>
					| { type?: string; path?: string; sha?: string; size?: number; encoding?: string; content?: string }
				>(`/repos/${owner}/${repo}/contents${contentPath}${refQuery}`, { signal: context.abortSignal });

				if (Array.isArray(payload)) {
					const lines = [
						`Directory ${slug}/${pathCheck.clean || "."} (${payload.length} entries):`,
						...payload.map((entry) => `- [${entry.type ?? "file"}] ${entry.path ?? entry.name ?? ""}${entry.size !== undefined ? ` (${entry.size}B)` : ""}`),
					];
					return {
						output: [{ type: "text", text: lines.join("\n") }],
						details: { repo: slug, kind: "directory", entries: payload.length },
					};
				}

				const hasBase64 = payload.encoding === "base64" && typeof payload.content === "string";
				const decoded = hasBase64
					? Buffer.from((payload.content ?? "").replace(/\s+/g, ""), "base64").toString("utf8")
					: typeof payload.content === "string"
						? payload.content
						: "";
				if (!hasBase64 && decoded.length === 0 && payload.type !== "symlink" && payload.type !== "submodule") {
					return {
						isError: true,
						output: [
							{
								type: "text",
								text: `File ${slug}/${payload.path ?? pathCheck.clean} (${payload.size ?? "?"}B) has no inline content (encoding=${payload.encoding ?? "none"}). Files over ~1 MB are not returned by the Contents API; fetch the raw media type instead.`,
							},
						],
						details: { repo: slug, kind: "file-too-large", path: payload.path ?? pathCheck.clean },
					};
				}

				const header = `File ${slug}/${payload.path ?? pathCheck.clean} (sha=${(payload.sha ?? "").slice(0, 12)}, size=${payload.size ?? decoded.length}B):`;
				return {
					output: [{ type: "text", text: `${header}\n\n${decoded}` }],
					details: { repo: slug, kind: "file", path: payload.path ?? pathCheck.clean, sha: payload.sha ?? "" },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("github_read_file failed", error) }] };
			}
		},
	});

	const searchCodeTool = createTenantScopedTool({
		name: "github_search_code",
		description: "Search code across a GitHub repository (or allowed repositories). Replay-safe.",
		parameters: SearchCodeParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context) => {
			const queryText = args.query.trim();
			if (!queryText) {
				return { isError: true, output: [{ type: "text", text: "Search query must not be empty." }] };
			}

			let repoQualifier = "";
			if (args.repo) {
				const resolved = client.resolveRepo(args.owner, args.repo);
				if (!resolved.ok) {
					return { isError: true, output: [{ type: "text", text: resolved.error }] };
				}
				repoQualifier = ` repo:${resolved.value.slug}`;
			} else if (client.allowedRepos !== undefined) {
				if (client.allowedRepos.length === 1) {
					repoQualifier = ` repo:${client.allowedRepos[0]}`;
				} else {
					return {
						isError: true,
						output: [
							{
								type: "text",
								text: "When allowedRepos policy is active, specify `repo` (and `owner` if needed) from the allowed repositories.",
							},
						],
					};
				}
			} else if (args.owner?.trim()) {
				if (!SAFE_SLUG.test(args.owner.trim())) {
					return { isError: true, output: [{ type: "text", text: `Invalid owner "${args.owner}".` }] };
				}
				repoQualifier = ` user:${args.owner.trim()}`;
			}

			const limit = Math.max(1, Math.min(30, Math.floor(args.limit ?? 10)));
			try {
				const data = await client.requestJson<{
					total_count?: number;
					items?: Array<{
						path?: string;
						sha?: string;
						html_url?: string;
						repository?: { full_name?: string };
					}>;
				}>(`/search/code?q=${encodeURIComponent(`${queryText}${repoQualifier}`)}&per_page=${limit}`, {
					signal: context.abortSignal,
				});

				const items = Array.isArray(data.items) ? data.items : [];
				const lines = [
					`Code search results (${items.length} shown of ${data.total_count ?? items.length}):`,
					...items.map(
						(item) =>
							`- ${item.repository?.full_name ?? ""}/${item.path ?? ""} (sha=${(item.sha ?? "").slice(0, 7)})${item.html_url ? ` ${item.html_url}` : ""}`,
					),
				];
				return {
					output: [{ type: "text", text: lines.join("\n") }],
					details: { totalCount: data.total_count ?? items.length, returned: items.length },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("github_search_code failed", error) }] };
			}
		},
	});

	const listWorkflowRunsTool = createTenantScopedTool({
		name: "github_list_workflow_runs",
		description: "List recent GitHub Actions workflow runs for a repository. Replay-safe.",
		parameters: ListWorkflowRunsParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context) => {
			const resolved = client.resolveRepo(args.owner, args.repo);
			if (!resolved.ok) {
				return { isError: true, output: [{ type: "text", text: resolved.error }] };
			}
			const { owner, repo, slug } = resolved.value;
			const limit = Math.max(1, Math.min(30, Math.floor(args.limit ?? 10)));
			const params = new URLSearchParams({ per_page: String(limit) });
			if (args.branch?.trim()) params.set("branch", args.branch.trim());
			if (args.status?.trim()) params.set("status", args.status.trim());

			try {
				const data = await client.requestJson<{
					total_count?: number;
					workflow_runs?: Array<{
						id?: number;
						name?: string;
						head_branch?: string;
						head_sha?: string;
						status?: string;
						conclusion?: string | null;
						created_at?: string;
						html_url?: string;
					}>;
				}>(`/repos/${owner}/${repo}/actions/runs?${params.toString()}`, { signal: context.abortSignal });

				const runs = Array.isArray(data.workflow_runs) ? data.workflow_runs : [];
				const lines = [
					`Workflow runs for ${slug} (${runs.length} shown of ${data.total_count ?? runs.length}):`,
					...runs.map(
						(r) =>
							`- #${r.id ?? "?"} [${r.status ?? "?"}/${r.conclusion ?? "pending"}] ${r.name ?? "workflow"} on ${r.head_branch ?? "?"} (${(r.head_sha ?? "").slice(0, 7)}) ${r.created_at ?? ""}`,
					),
				];
				return {
					output: [{ type: "text", text: lines.join("\n") }],
					details: { repo: slug, count: runs.length },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("github_list_workflow_runs failed", error) }] };
			}
		},
	});

	const workflowJobsTool = createTenantScopedTool({
		name: "github_workflow_jobs",
		description: "List jobs and failed steps for a specific GitHub Actions workflow run. Replay-safe.",
		parameters: WorkflowJobsParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context) => {
			const resolved = client.resolveRepo(args.owner, args.repo);
			if (!resolved.ok) {
				return { isError: true, output: [{ type: "text", text: resolved.error }] };
			}
			const { owner, repo, slug } = resolved.value;

			try {
				const data = await client.requestJson<{
					jobs?: Array<{
						id?: number;
						name?: string;
						status?: string;
						conclusion?: string | null;
						html_url?: string;
						steps?: Array<{ number?: number; name?: string; status?: string; conclusion?: string | null }>;
					}>;
				}>(`/repos/${owner}/${repo}/actions/runs/${args.runId}/jobs?per_page=100`, { signal: context.abortSignal });

				const jobs = Array.isArray(data.jobs) ? data.jobs : [];
				const lines: string[] = [`Jobs for ${slug} run #${args.runId} (${jobs.length} job(s)):`];
				for (const job of jobs) {
					lines.push(`- Job #${job.id ?? "?"} "${job.name ?? "job"}" [${job.status ?? "?"}/${job.conclusion ?? "pending"}]`);
					const failedSteps = (job.steps ?? []).filter(
						(s) => s.conclusion === "failure" || s.conclusion === "cancelled" || s.conclusion === "timed_out",
					);
					for (const step of failedSteps) {
						lines.push(`  ! Failed step #${step.number ?? "?"}: ${step.name ?? "step"} (${step.conclusion})`);
					}
				}
				return {
					output: [{ type: "text", text: lines.join("\n") }],
					details: { repo: slug, runId: args.runId, jobCount: jobs.length },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("github_workflow_jobs failed", error) }] };
			}
		},
	});

	const getPrTool = createTenantScopedTool({
		name: "github_get_pr",
		description: "Fetch pull request metadata, changed files, and patch snippets. Replay-safe.",
		parameters: GetPrParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context) => {
			const resolved = client.resolveRepo(args.owner, args.repo);
			if (!resolved.ok) {
				return { isError: true, output: [{ type: "text", text: resolved.error }] };
			}
			const { owner, repo, slug } = resolved.value;

			try {
				const [pr, files] = await Promise.all([
					client.requestJson<{
						number?: number;
						title?: string;
						state?: string;
						draft?: boolean;
						merged?: boolean;
						mergeable?: boolean | null;
						body?: string | null;
						html_url?: string;
						user?: { login?: string };
						head?: { ref?: string; sha?: string };
						base?: { ref?: string };
					}>(`/repos/${owner}/${repo}/pulls/${args.pullNumber}`, { signal: context.abortSignal }),
					client.requestJson<
						Array<{
							filename?: string;
							status?: string;
							additions?: number;
							deletions?: number;
							patch?: string;
						}>
					>(`/repos/${owner}/${repo}/pulls/${args.pullNumber}/files?per_page=100`, { signal: context.abortSignal }),
				]);

				const fileList = Array.isArray(files) ? files : [];
				const lines: string[] = [
					`PR #${pr.number ?? args.pullNumber}: ${pr.title ?? "(untitled)"}`,
					`State: ${pr.state ?? "?"}${pr.draft ? " (draft)" : ""}${pr.merged ? " (merged)" : ""} | Author: ${pr.user?.login ?? "?"}`,
					`Branch: ${pr.head?.ref ?? "?"} -> ${pr.base?.ref ?? "?"}`,
					...(pr.html_url ? [`URL: ${pr.html_url}`] : []),
					...(pr.body ? ["", "Description:", pr.body.slice(0, 1500)] : []),
					"",
					`Changed files (${fileList.length}):`,
				];
				for (const f of fileList) {
					lines.push(`- ${f.filename ?? "?"} [${f.status ?? "modified"}] (+${f.additions ?? 0}/-${f.deletions ?? 0})`);
					if (f.patch) {
						const snippet = f.patch.length > 600 ? `${f.patch.slice(0, 600)}\n... [patch truncated]` : f.patch;
						lines.push("```diff", snippet, "```");
					}
				}
				return {
					output: [{ type: "text", text: lines.join("\n") }],
					details: { repo: slug, pullNumber: args.pullNumber, changedFiles: fileList.length },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("github_get_pr failed", error) }] };
			}
		},
	});

	const listIssuesTool = createTenantScopedTool({
		name: "github_list_issues",
		description: "List issues (and pull requests) for a GitHub repository. Replay-safe.",
		parameters: ListIssuesParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context) => {
			const resolved = client.resolveRepo(args.owner, args.repo);
			if (!resolved.ok) {
				return { isError: true, output: [{ type: "text", text: resolved.error }] };
			}
			const { owner, repo, slug } = resolved.value;
			const state = args.state ?? "open";
			const limit = Math.max(1, Math.min(50, Math.floor(args.limit ?? 20)));

			try {
				const issues = await client.requestJson<
					Array<{
						number?: number;
						title?: string;
						state?: string;
						pull_request?: unknown;
						user?: { login?: string };
						labels?: Array<{ name?: string }>;
						updated_at?: string;
					}>
				>(`/repos/${owner}/${repo}/issues?state=${encodeURIComponent(state)}&per_page=${limit}`, {
					signal: context.abortSignal,
				});

				const list = Array.isArray(issues) ? issues : [];
				const lines = [
					`Issues for ${slug} (state=${state}, ${list.length} item(s)):`,
					...list.map((i) => {
						const kind = i.pull_request ? "PR" : "Issue";
						const labels = (i.labels ?? [])
							.map((l) => l.name)
							.filter(Boolean)
							.join(", ");
						return `- [${kind}] #${i.number ?? "?"} (${i.state ?? "?"}) ${i.title ?? ""} by ${i.user?.login ?? "?"}${labels ? ` [${labels}]` : ""}`;
					}),
				];
				return {
					output: [{ type: "text", text: lines.join("\n") }],
					details: { repo: slug, count: list.length },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("github_list_issues failed", error) }] };
			}
		},
	});

	const createBranchAndCommitTool = createTenantScopedTool({
		name: "github_create_branch_and_commit",
		description:
			"Create a new feature/fix branch from a base branch and commit a single file via GitHub Contents API. Refuses to target main, master, or the repository's default branch.",
		parameters: CreateBranchAndCommitParams,
		replay: "unsafe",
		callers: ["model"],
		execute: async (args, _tenant, _api, context): Promise<ToolExecutionResult> => {
			const resolved = client.resolveRepo(args.owner, args.repo);
			if (!resolved.ok) {
				return { isError: true, output: [{ type: "text", text: resolved.error }] };
			}
			const branchCheck = validateBranchName(args.newBranch);
			if (!branchCheck.ok) {
				return { isError: true, output: [{ type: "text", text: branchCheck.error }] };
			}
			const newBranch = branchCheck.branch;
			if (PROTECTED_BRANCH_NAMES.has(newBranch.toLowerCase())) {
				return {
					isError: true,
					output: [
						{
							type: "text",
							text: `Refused: direct commits to protected branch "${newBranch}" are forbidden. Use a new feature/fix branch.`,
						},
					],
					details: { blocked: true, branch: newBranch },
				};
			}

			const pathCheck = encodeRepoPath(args.filePath);
			if (!pathCheck.ok || !pathCheck.clean) {
				return {
					isError: true,
					output: [{ type: "text", text: pathCheck.ok ? "File path must not be empty." : pathCheck.error }],
				};
			}

			const { owner, repo, slug } = resolved.value;

			try {
				const repoInfo = await client.requestJson<{ default_branch?: string }>(`/repos/${owner}/${repo}`, {
					signal: context.abortSignal,
				});
				const defaultBranch = repoInfo.default_branch?.trim() || "main";
				if (newBranch.toLowerCase() === defaultBranch.toLowerCase()) {
					return {
						isError: true,
						output: [
							{
								type: "text",
								text: `Refused: newBranch "${newBranch}" matches the repository default branch "${defaultBranch}". Create a separate feature/fix branch.`,
							},
						],
						details: { blocked: true, branch: newBranch },
					};
				}

				const baseBranchInput = args.baseBranch?.trim() || defaultBranch;
				const baseCheck = validateBranchName(baseBranchInput);
				if (!baseCheck.ok) {
					return { isError: true, output: [{ type: "text", text: baseCheck.error }] };
				}
				const baseBranch = baseCheck.branch;

				const baseRef = await client.requestJson<{ object?: { sha?: string } }>(
					`/repos/${owner}/${repo}/git/ref/heads/${encodeURIComponent(baseBranch)}`,
					{ signal: context.abortSignal },
				);
				const baseSha = baseRef.object?.sha;
				if (!baseSha) {
					return {
						isError: true,
						output: [{ type: "text", text: `Could not resolve SHA for base branch "${baseBranch}".` }],
					};
				}

				await client.requestJson(`/repos/${owner}/${repo}/git/refs`, {
					method: "POST",
					body: {
						ref: `refs/heads/${newBranch}`,
						sha: baseSha,
					},
					signal: context.abortSignal,
				});

				let existingSha: string | undefined;
				try {
					const existing = await client.requestJson<{ sha?: string }>(
						`/repos/${owner}/${repo}/contents/${pathCheck.encoded}?ref=${encodeURIComponent(newBranch)}`,
						{ signal: context.abortSignal },
					);
					if (typeof existing?.sha === "string") {
						existingSha = existing.sha;
					}
				} catch (err) {
					if (!(err instanceof GitHubHttpError && err.status === 404)) {
						throw err;
					}
				}

				const commitRes = await client.requestJson<{
					commit?: { sha?: string; html_url?: string };
					content?: { path?: string; sha?: string };
				}>(`/repos/${owner}/${repo}/contents/${pathCheck.encoded}`, {
					method: "PUT",
					body: {
						message: args.commitMessage,
						content: Buffer.from(args.content, "utf8").toString("base64"),
						branch: newBranch,
						...(existingSha ? { sha: existingSha } : {}),
					},
					signal: context.abortSignal,
				});

				const commitSha = commitRes.commit?.sha ?? "";
				return {
					output: [
						{
							type: "text",
							text: [
								`Created branch "${newBranch}" from "${baseBranch}" (${baseSha.slice(0, 7)}) and committed "${pathCheck.clean}" in ${slug}.`,
								`Commit SHA: ${commitSha || "unknown"}`,
								...(commitRes.commit?.html_url ? [`URL: ${commitRes.commit.html_url}`] : []),
							].join("\n"),
						},
					],
					details: {
						repo: slug,
						branch: newBranch,
						baseBranch,
						filePath: pathCheck.clean,
						commitSha,
					},
				};
			} catch (error) {
				return {
					isError: true,
					output: [{ type: "text", text: errorText("github_create_branch_and_commit failed", error) }],
				};
			}
		},
	});

	const openPrTool = createTenantScopedTool({
		name: "github_open_pr",
		description: "Open a pull request from a feature/fix head branch into a target base branch. Refuses head=main/master or head===base.",
		parameters: OpenPrParams,
		replay: "unsafe",
		callers: ["model"],
		execute: async (args, _tenant, _api, context): Promise<ToolExecutionResult> => {
			const resolved = client.resolveRepo(args.owner, args.repo);
			if (!resolved.ok) {
				return { isError: true, output: [{ type: "text", text: resolved.error }] };
			}
			const headCheck = validateBranchName(args.head);
			if (!headCheck.ok) {
				return { isError: true, output: [{ type: "text", text: headCheck.error }] };
			}
			const head = headCheck.branch;
			if (PROTECTED_BRANCH_NAMES.has(head.toLowerCase())) {
				return {
					isError: true,
					output: [{ type: "text", text: `Refused: PR head branch cannot be "${head}".` }],
					details: { blocked: true, head },
				};
			}

			const { owner, repo, slug } = resolved.value;

			try {
				const repoInfo = await client.requestJson<{ default_branch?: string }>(`/repos/${owner}/${repo}`, {
					signal: context.abortSignal,
				});
				const defaultBranch = repoInfo.default_branch?.trim() || "main";
				if (head.toLowerCase() === defaultBranch.toLowerCase()) {
					return {
						isError: true,
						output: [{ type: "text", text: `Refused: PR head branch cannot be the repository default branch "${defaultBranch}".` }],
						details: { blocked: true, head, defaultBranch },
					};
				}
				let base = args.base?.trim() ? normalizeBranchName(args.base) : defaultBranch;
				const baseCheck = validateBranchName(base);
				if (!baseCheck.ok) {
					return { isError: true, output: [{ type: "text", text: baseCheck.error }] };
				}
				if (head.toLowerCase() === baseCheck.branch.toLowerCase()) {
					return {
						isError: true,
						output: [{ type: "text", text: `Refused: PR head branch "${head}" must differ from base branch "${baseCheck.branch}".` }],
						details: { blocked: true, head, base: baseCheck.branch },
					};
				}

				const pr = await client.requestJson<{
					number?: number;
					title?: string;
					html_url?: string;
					draft?: boolean;
				}>(`/repos/${owner}/${repo}/pulls`, {
					method: "POST",
					body: {
						title: args.title,
						body: args.body,
						head,
						base: baseCheck.branch,
						draft: args.draft === true,
					},
					signal: context.abortSignal,
				});

				return {
					output: [
						{
							type: "text",
							text: [
								`Opened PR #${pr.number ?? "?"} in ${slug}: ${pr.title ?? args.title}`,
								`Branch: ${head} -> ${baseCheck.branch}${pr.draft ? " (draft)" : ""}`,
								...(pr.html_url ? [`URL: ${pr.html_url}`] : []),
							].join("\n"),
						},
					],
					details: {
						repo: slug,
						pullNumber: pr.number ?? 0,
						head,
						base: baseCheck.branch,
					},
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("github_open_pr failed", error) }] };
			}
		},
	});

	const commentTool = createTenantScopedTool({
		name: "github_comment",
		description: "Post a comment on a GitHub issue or pull request.",
		parameters: CommentParams,
		replay: "unsafe",
		callers: ["model"],
		execute: async (args, _tenant, _api, context) => {
			const resolved = client.resolveRepo(args.owner, args.repo);
			if (!resolved.ok) {
				return { isError: true, output: [{ type: "text", text: resolved.error }] };
			}
			const { owner, repo, slug } = resolved.value;

			try {
				const comment = await client.requestJson<{ id?: number; html_url?: string }>(
					`/repos/${owner}/${repo}/issues/${args.issueNumber}/comments`,
					{
						method: "POST",
						body: { body: args.body },
						signal: context.abortSignal,
					},
				);
				return {
					output: [
						{
							type: "text",
							text: `Posted comment #${comment.id ?? "?"} on ${slug}#${args.issueNumber}.${comment.html_url ? ` URL: ${comment.html_url}` : ""}`,
						},
					],
					details: { repo: slug, issueNumber: args.issueNumber, commentId: comment.id ?? 0 },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("github_comment failed", error) }] };
			}
		},
	});

	const rerunWorkflowTool = createTenantScopedTool({
		name: "github_rerun_workflow",
		description: "Trigger a re-run of a GitHub Actions workflow run (all jobs or failed jobs only).",
		parameters: RerunWorkflowParams,
		replay: "unsafe",
		callers: ["model"],
		execute: async (args, _tenant, _api, context) => {
			const resolved = client.resolveRepo(args.owner, args.repo);
			if (!resolved.ok) {
				return { isError: true, output: [{ type: "text", text: resolved.error }] };
			}
			const { owner, repo, slug } = resolved.value;
			const suffix = args.failedOnly ? "rerun-failed-jobs" : "rerun";

			try {
				await client.requestJson(`/repos/${owner}/${repo}/actions/runs/${args.runId}/${suffix}`, {
					method: "POST",
					signal: context.abortSignal,
				});
				return {
					output: [
						{
							type: "text",
							text: `Requested ${args.failedOnly ? "failed-jobs " : ""}re-run of workflow run #${args.runId} in ${slug}.`,
						},
					],
					details: { repo: slug, runId: args.runId, failedOnly: args.failedOnly === true },
				};
			} catch (error) {
				return { isError: true, output: [{ type: "text", text: errorText("github_rerun_workflow failed", error) }] };
			}
		},
	});

	return defineToolPack({
		name: "github",
		description:
			"GitHub repository inspection, CI diagnostics, issue/PR review, branch+commit creation, and PR workflows.",
		tools: [
			repoOverviewTool,
			readFileTool,
			searchCodeTool,
			listWorkflowRunsTool,
			workflowJobsTool,
			getPrTool,
			listIssuesTool,
			createBranchAndCommitTool,
			openPrTool,
			commentTool,
			rerunWorkflowTool,
		],
	});
}
