---
name: vps-health-diagnostics
description: Read-only-first VPS infrastructure diagnostics workflow using hardened SSH inspection actions before proposing any mutating host remediation.
version: 1
tags: [devops, vps, ssh, diagnostics, docker]
---

# VPS Health Diagnostics Workflow

Use this skill when investigating high CPU/memory load, full disks, crashed containers, Traefik/Dokploy outages, or unreachable ports on a Linux VPS.

## Procedure

1. Search long-term memory with `memory_search` for host layout, critical services, and maintenance constraints.
2. Start strictly with read-only `vps_inspect` calls (safe in Plan Mode):
   - Baseline overview: `vps_inspect({ action: "dokploy_status" })` and `vps_inspect({ action: "uptime" })`.
   - Resource pressure: `vps_inspect({ action: "disk_usage" })` and `vps_inspect({ action: "memory_usage" })`.
   - Container inventory & load: `vps_inspect({ action: "docker_ps" })` and `vps_inspect({ action: "docker_stats" })`.
3. Drill into unhealthy containers or host daemons:
   - Container state/OOMKill/restart count: `vps_inspect({ action: "docker_inspect", target: "<container>" })`.
   - Recent container logs: `vps_inspect({ action: "docker_logs", target: "<container>", tail: 150 })`.
   - Systemd unit health: `vps_inspect({ action: "systemctl_status", target: "docker" })` and `vps_inspect({ action: "journalctl", target: "docker", tail: 100 })`.
   - Network listeners: `vps_inspect({ action: "ports" })`.
4. If any output is offloaded to an artifact, inspect focused sections using `artifact_read`.
5. Formulate a concise root-cause diagnosis and step-by-step remediation plan (`plan_set`) before running any mutating command.
6. Only run `vps_exec` for narrow, reversible remediation commands once authorized (never attempt destructive disk, root-filesystem, power-state, or auth-file mutations).
7. Re-run `vps_inspect` after remediation to confirm healthy disk, memory, and container state.
