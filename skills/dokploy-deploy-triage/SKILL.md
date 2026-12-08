---
name: dokploy-deploy-triage
description: Structured read-first workflow for diagnosing failed Dokploy deployments, runtime crashes, and Traefik routing issues before triggering redeploys or env changes.
version: 1
tags: [devops, dokploy, triage, deployment]
---

# Dokploy Deployment Triage Workflow

Use this skill whenever a Dokploy application or Docker Compose stack fails to build, fails health checks, returns 502/503/404 through Traefik, or exhibits degraded behavior after a deploy.

## Procedure

1. Check long-term memory with `memory_search` for known environment quirks, past incidents, or deployment constraints.
2. Inventory projects and locate the exact `applicationId` or `composeId` using `dokploy_list_projects`.
3. Inspect the target configuration and status with `dokploy_get_application` or `dokploy_get_compose`.
4. Review recent deployment history via `dokploy_list_deployments` and identify the latest failed or stalled `deploymentId`.
5. Pull diagnostic logs in order:
   - Build/deploy logs: `dokploy_read_logs` with `targetType: "deployment"`.
   - Runtime container logs: `dokploy_read_logs` with `targetType: "application"` (or `"compose"` + `containerId`).
   - If large outputs are offloaded, read targeted slices with `artifact_read`.
6. For HTTP routing, TLS, or 502/404 errors, inspect Traefik rules with `dokploy_read_traefik_config` and verify host connectivity with `dokploy_server_status` (or `vps_inspect` with `action: "dokploy_status"`).
7. Correlate findings with recent commits or CI runs if the failure is code-related (`github_repo_overview` / `github_list_workflow_runs`).
8. Only after identifying the root cause and confirming preconditions (and human approval if gated):
   - Apply targeted fixes (`dokploy_update_env`, `dokploy_reload_application`, `dokploy_redeploy`, or `dokploy_control_service`).
   - Never print or echo secret environment values in summaries.
   - Verify the service recovers by re-checking `dokploy_list_deployments` and `dokploy_read_logs`.
