---
name: personal-daily-ops
description: Daily personal operations workflow for morning briefings, task prioritization, notes, reminders, and delegating DevOps tasks to specialist subagents.
version: 1
tags: [personal, productivity]
---

# Personal Daily Operations Workflow

Use this skill for daily planning, inbox/task triage, note organization, reminder tracking, and routing infrastructure requests safely.

## 1. Daily Briefing & Triage

1. Call `personal_daily_briefing` to gather overdue tasks, open tasks, due/upcoming reminders, and pinned/recent notes in one call.
2. When user context or recurring preferences might matter, check long-term memory with `memory_search`.
3. Present the briefing in priority order:
   - Overdue items and urgent tasks first.
   - Reminders due today next.
   - Top 3–5 focus actions with concrete next steps.

## 2. Tasks, Notes, and Reminders

- **Tasks:** Capture actionable items with `personal_task_create` (set clear `priority`, `dueAt` ISO-8601 timestamp, and short `tags`). Update progress or mark completed via `personal_task_update`.
- **Notes:** Save structured reference notes with `personal_note_save` (set `pinned: true` for active project hubs or checklists). Search first with `personal_note_search` before creating duplicates, and read full text with `personal_note_get`.
- **Reminders:** Schedule time-bound follow-ups with `personal_reminder_set` and clear handled reminders with `personal_reminder_ack`.
- **Long-Term Preferences:** Pin stable facts or standing user preferences via `memory_pin` instead of burying them in temporary notes.

## 3. Delegating DevOps & Infrastructure Work

Do not attempt direct VPS, Dokploy, or GitHub mutations from the personal assistant profile:
- For read-only diagnostics, log inspection, deployment status, or issue/PR triage, call `subagent_delegate` with `profile: "devops-triage"`.
- For deployments, restarts, rollbacks, or repository/server changes, launch `profile: "devops-ops"` via `subagent_start` (durable background run), then track progress or pending human approvals via `subagent_status`.
- Summarize subagent findings and any pending approval IDs clearly back to the user.
