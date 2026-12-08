---
name: github-ci-and-pr-fix
description: Safe end-to-end GitHub CI failure triage and branch-based PR remediation workflow that never commits directly to protected default branches.
version: 1
tags: [devops, github, ci, pr, remediation]
---

# GitHub CI Triage and PR Fix Workflow

Use this skill when diagnosing failing GitHub Actions workflows, reviewing pull requests, or proposing targeted code/configuration fixes via pull request.

## Procedure

1. Establish repository context with `github_repo_overview` (confirm default branch, recent commits, and open PRs).
2. Inspect CI health:
   - List recent runs via `github_list_workflow_runs` (filter by `branch` or `status: "failure"` as needed).
   - Inspect failing jobs and exact failing step names with `github_workflow_jobs`.
3. Inspect relevant code and PR context (read-only):
   - Use `github_get_pr` to review PR metadata, changed files, and diff patches.
   - Use `github_search_code` and `github_read_file` to inspect source files, lockfiles, Dockerfiles, or workflow YAML definitions.
   - Check related context via `github_list_issues` and `memory_search`.
4. Decide on the narrowest safe fix:
   - For transient infrastructure flakes with no code fault, propose `github_rerun_workflow` with `failedOnly: true`.
   - For code/config bugs, prepare the minimal file fix and verify it does not introduce secrets or unrelated changes.
5. Apply changes strictly on a dedicated feature/fix branch (NEVER `main`, `master`, or the default branch):
   - Create branch and commit the fix via `github_create_branch_and_commit` (e.g. `fix/ci-build-config`).
   - Open a clear pull request via `github_open_pr` explaining the failure evidence, root cause, and fix.
   - Optionally post a concise status update via `github_comment` on the linked issue or PR.
