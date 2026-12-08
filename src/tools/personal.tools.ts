import { arr, bool, int, nul, num, obj, oneOf, opt, str, union } from "@earendil-works/pi-schema";
import type { ToolPackDefinition } from "../harness/registry.js";
import type {
	PersonalNote,
	PersonalReminder,
	PersonalTask,
	SqlitePersonalStore,
} from "../personal/personal-store.js";
import { createTenantScopedTool, defineToolPack } from "./tool-pack.js";

/** Read-only personal assistant tools safe to execute in Plan Mode. */
export const PERSONAL_READ_ONLY_TOOLS: readonly string[] = [
	"personal_task_list",
	"personal_note_get",
	"personal_note_search",
	"personal_reminder_list",
	"personal_daily_briefing",
];

/** RBAC permission mapping for every tool in the `personal` ToolPack. */
export const PERSONAL_TOOL_PERMISSIONS: Readonly<Record<string, string>> = {
	personal_task_list: "personal:read",
	personal_note_get: "personal:read",
	personal_note_search: "personal:read",
	personal_reminder_list: "personal:read",
	personal_daily_briefing: "personal:read",
	personal_task_create: "personal:write",
	personal_task_update: "personal:write",
	personal_note_save: "personal:write",
	personal_note_delete: "personal:write",
	personal_reminder_set: "personal:write",
	personal_reminder_ack: "personal:write",
};

const TaskStatusSchema = oneOf(["open", "in_progress", "done", "cancelled"] as const);
const TaskPrioritySchema = oneOf(["low", "medium", "high", "urgent"] as const);
const ReminderStatusSchema = oneOf(["pending", "acknowledged", "cancelled"] as const);
const TimestampSchema = union([
	str({ description: "ISO-8601 date/time string (e.g. '2026-05-01T09:00:00Z') or epoch milliseconds string." }),
	num({ description: "Epoch milliseconds timestamp." }),
]);

const TaskListParams = obj({
	status: opt(TaskStatusSchema),
	priority: opt(TaskPrioritySchema),
	tag: opt(str({ description: "Optional tag filter (exact case-insensitive match)." })),
	limit: opt(int({ minimum: 1, maximum: 100, description: "Maximum number of tasks to return (default 50)." })),
});

const TaskCreateParams = obj({
	title: str({ description: "Short actionable task title." }),
	notes: opt(str({ description: "Optional details or context for the task." })),
	priority: opt(TaskPrioritySchema),
	dueAt: opt(TimestampSchema),
	tags: opt(arr(str(), { maxItems: 20, description: "Optional organizational tags." })),
});

const TaskUpdateParams = obj({
	taskId: str({ description: "ID of the task to update." }),
	status: opt(TaskStatusSchema),
	title: opt(str({ description: "Updated task title." })),
	notes: opt(union([str(), nul()])),
	priority: opt(TaskPrioritySchema),
	dueAt: opt(union([str(), num(), nul()])),
	tags: opt(arr(str(), { maxItems: 20, description: "Replacement tag list." })),
});

const NoteGetParams = obj({
	noteId: str({ description: "ID of the note to retrieve." }),
});

const NoteSearchParams = obj({
	query: opt(str({ description: "Search keywords matched against note title, body, and tags." })),
	tag: opt(str({ description: "Optional tag filter." })),
	pinnedOnly: opt(bool({ description: "When true, return only pinned notes." })),
	limit: opt(int({ minimum: 1, maximum: 50, description: "Maximum number of notes to return (default 20)." })),
});

const NoteSaveParams = obj({
	noteId: opt(str({ description: "Existing note ID to update; omit to create a new note." })),
	title: str({ description: "Concise note title." }),
	body: str({ description: "Markdown or plain-text note body." }),
	tags: opt(arr(str(), { maxItems: 20, description: "Optional organizational tags." })),
	pinned: opt(bool({ description: "Whether to pin this note in daily briefings and search results." })),
});

const NoteDeleteParams = obj({
	noteId: str({ description: "ID of the note to delete." }),
});

const ReminderListParams = obj({
	status: opt(ReminderStatusSchema),
	dueBefore: opt(TimestampSchema),
	limit: opt(int({ minimum: 1, maximum: 100, description: "Maximum number of reminders to return (default 50)." })),
});

const ReminderSetParams = obj({
	message: str({ description: "Reminder message." }),
	dueAt: TimestampSchema,
	recurrence: opt(str({ description: "Optional recurrence rule (e.g. 'daily', 'weekly', 'weekdays')." })),
});

const ReminderAckParams = obj({
	reminderId: str({ description: "ID of the reminder to acknowledge." }),
});

const DailyBriefingParams = obj({});

const MAX_EPOCH_MS = 8.64e15;
const EPOCH_RANGE_NOTE = "Use epoch milliseconds within the ISO date range.";

function parseTimestamp(value: string | number | null | undefined): { ok: true; value: number | null | undefined } | { ok: false; error: string } {
	if (value === undefined) return { ok: true, value: undefined };
	if (value === null) return { ok: true, value: null };
	if (typeof value === "number") {
		if (!Number.isFinite(value)) return { ok: false, error: `Invalid numeric timestamp: ${value}` };
		if (Math.abs(value) > MAX_EPOCH_MS) return { ok: false, error: `Epoch timestamp out of range: ${value}. ${EPOCH_RANGE_NOTE}` };
		return { ok: true, value: Math.trunc(value) };
	}
	const trimmed = value.trim();
	if (trimmed === "") return { ok: true, value: null };
	if (/^-?\d+$/.test(trimmed)) {
		const parsed = Number(trimmed);
		if (!Number.isSafeInteger(parsed) || Math.abs(parsed) > MAX_EPOCH_MS) {
			return { ok: false, error: `Invalid epoch timestamp: "${value}". ${EPOCH_RANGE_NOTE}` };
		}
		return { ok: true, value: parsed };
	}
	const parsed = Date.parse(trimmed);
	if (Number.isNaN(parsed)) {
		return { ok: false, error: `Invalid date/time "${value}". Use ISO-8601 (e.g. "2026-05-01T09:00:00Z") or epoch ms.` };
	}
	return { ok: true, value: parsed };
}

function formatIso(ms: number): string {
	return new Date(ms).toISOString();
}

function formatTaskLine(task: PersonalTask): string {
	const due = task.dueAt !== undefined ? ` due=${formatIso(task.dueAt)}` : "";
	const tags = task.tags.length > 0 ? ` [${task.tags.join(", ")}]` : "";
	const notes = task.notes ? ` — ${task.notes}` : "";
	return `- [${task.id}] (${task.status}, ${task.priority}${due}) ${task.title}${tags}${notes}`;
}

function formatNoteSummary(note: PersonalNote): string {
	const pin = note.pinned ? " [pinned]" : "";
	const tags = note.tags.length > 0 ? ` [${note.tags.join(", ")}]` : "";
	const preview = note.body.length > 140 ? `${note.body.slice(0, 140)}…` : note.body;
	return `- [${note.id}]${pin} ${note.title}${tags}: ${preview.replace(/\s+/g, " ")}`;
}

function formatReminderLine(reminder: PersonalReminder): string {
	const rec = reminder.recurrence ? ` (${reminder.recurrence})` : "";
	return `- [${reminder.id}] (${reminder.status}, due=${formatIso(reminder.dueAt)}${rec}) ${reminder.message}`;
}

/**
 * Native tenant- and user-scoped personal assistant ToolPack:
 * tasks, notes, reminders, and daily briefings.
 */
export function createPersonalToolPack(store: SqlitePersonalStore): ToolPackDefinition {
	const taskList = createTenantScopedTool({
		name: "personal_task_list",
		description: "List personal tasks filtered by status, priority, or tag. Safe to replay.",
		parameters: TaskListParams,
		replay: "safe",
		execute: async (args, tenant) => {
			const tasks = store.listTasks(tenant.tenantId, tenant.userId, {
				...(args.status !== undefined ? { status: args.status } : {}),
				...(args.priority !== undefined ? { priority: args.priority } : {}),
				...(args.tag !== undefined ? { tag: args.tag } : {}),
				...(args.limit !== undefined ? { limit: args.limit } : {}),
			});
			if (tasks.length === 0) {
				return {
					output: [{ type: "text", text: "No personal tasks matched the filter." }],
					details: { count: 0, ids: [] as string[] },
				};
			}
			return {
				output: [{ type: "text", text: `Personal tasks (${tasks.length}):\n${tasks.map(formatTaskLine).join("\n")}` }],
				details: { count: tasks.length, ids: tasks.map((t) => t.id) },
			};
		},
	});

	const taskCreate = createTenantScopedTool({
		name: "personal_task_create",
		description: "Create a new personal task with optional notes, priority, due date, and tags.",
		parameters: TaskCreateParams,
		replay: "unsafe",
		execute: async (args, tenant) => {
			const parsedDue = parseTimestamp(args.dueAt);
			if (!parsedDue.ok) {
				return { isError: true, output: [{ type: "text", text: parsedDue.error }] };
			}
			try {
				const task = store.createTask(tenant.tenantId, tenant.userId, {
					title: args.title,
					...(args.notes !== undefined ? { notes: args.notes } : {}),
					...(args.priority !== undefined ? { priority: args.priority } : {}),
					...(typeof parsedDue.value === "number" ? { dueAt: parsedDue.value } : {}),
					...(args.tags !== undefined ? { tags: args.tags } : {}),
				});
				return {
					output: [{ type: "text", text: `Created task:\n${formatTaskLine(task)}` }],
					details: { taskId: task.id, status: task.status, priority: task.priority },
				};
			} catch (error) {
				return {
					isError: true,
					output: [{ type: "text", text: error instanceof Error ? error.message : String(error) }],
				};
			}
		},
	});

	const taskUpdate = createTenantScopedTool({
		name: "personal_task_update",
		description: "Update an existing personal task's status, title, notes, priority, due date, or tags.",
		parameters: TaskUpdateParams,
		replay: "unsafe",
		execute: async (args, tenant) => {
			const parsedDue = parseTimestamp(args.dueAt);
			if (!parsedDue.ok) {
				return { isError: true, output: [{ type: "text", text: parsedDue.error }] };
			}
			try {
				const updated = store.updateTask(tenant.tenantId, tenant.userId, args.taskId, {
					...(args.status !== undefined ? { status: args.status } : {}),
					...(args.title !== undefined ? { title: args.title } : {}),
					...(args.notes !== undefined ? { notes: args.notes } : {}),
					...(args.priority !== undefined ? { priority: args.priority } : {}),
					...(parsedDue.value !== undefined ? { dueAt: parsedDue.value } : {}),
					...(args.tags !== undefined ? { tags: args.tags } : {}),
				});
				if (!updated) {
					return {
						isError: true,
						output: [{ type: "text", text: `Task "${args.taskId}" not found.` }],
					};
				}
				return {
					output: [{ type: "text", text: `Updated task:\n${formatTaskLine(updated)}` }],
					details: { taskId: updated.id, status: updated.status, priority: updated.priority },
				};
			} catch (error) {
				return {
					isError: true,
					output: [{ type: "text", text: error instanceof Error ? error.message : String(error) }],
				};
			}
		},
	});

	const noteGet = createTenantScopedTool({
		name: "personal_note_get",
		description: "Read the full contents of a personal note by ID. Safe to replay.",
		parameters: NoteGetParams,
		replay: "safe",
		execute: async (args, tenant) => {
			const note = store.getNote(tenant.tenantId, tenant.userId, args.noteId);
			if (!note) {
				return {
					isError: true,
					output: [{ type: "text", text: `Note "${args.noteId}" not found.` }],
				};
			}
			const metaLine = [
				`ID: ${note.id}`,
				`Pinned: ${note.pinned ? "yes" : "no"}`,
				...(note.tags.length > 0 ? [`Tags: ${note.tags.join(", ")}`] : []),
				`Updated: ${formatIso(note.updatedAt)}`,
			].join(" | ");
			return {
				output: [{ type: "text", text: `# ${note.title}\n${metaLine}\n\n${note.body}` }],
				details: { noteId: note.id, pinned: note.pinned },
			};
		},
	});

	const noteSearch = createTenantScopedTool({
		name: "personal_note_search",
		description: "Search personal notes by keywords, tag, or pinned status (pinned notes appear first). Safe to replay.",
		parameters: NoteSearchParams,
		replay: "safe",
		execute: async (args, tenant) => {
			const notes = store.searchNotes(tenant.tenantId, tenant.userId, {
				...(args.query !== undefined ? { query: args.query } : {}),
				...(args.tag !== undefined ? { tag: args.tag } : {}),
				...(args.pinnedOnly !== undefined ? { pinnedOnly: args.pinnedOnly } : {}),
				...(args.limit !== undefined ? { limit: args.limit } : {}),
			});
			if (notes.length === 0) {
				return {
					output: [{ type: "text", text: "No personal notes matched your search." }],
					details: { count: 0, ids: [] as string[] },
				};
			}
			return {
				output: [{ type: "text", text: `Personal notes (${notes.length}):\n${notes.map(formatNoteSummary).join("\n")}` }],
				details: { count: notes.length, ids: notes.map((n) => n.id) },
			};
		},
	});

	const noteSave = createTenantScopedTool({
		name: "personal_note_save",
		description: "Create a new personal note or update an existing note by noteId.",
		parameters: NoteSaveParams,
		replay: "unsafe",
		execute: async (args, tenant) => {
			try {
				const saved = store.saveNote(tenant.tenantId, tenant.userId, {
					...(args.noteId !== undefined ? { id: args.noteId } : {}),
					title: args.title,
					body: args.body,
					...(args.tags !== undefined ? { tags: args.tags } : {}),
					...(args.pinned !== undefined ? { pinned: args.pinned } : {}),
				});
				return {
					output: [{ type: "text", text: `Saved note:\n${formatNoteSummary(saved)}` }],
					details: { noteId: saved.id, pinned: saved.pinned },
				};
			} catch (error) {
				return {
					isError: true,
					output: [{ type: "text", text: error instanceof Error ? error.message : String(error) }],
				};
			}
		},
	});

	const noteDelete = createTenantScopedTool({
		name: "personal_note_delete",
		description: "Delete a personal note by ID.",
		parameters: NoteDeleteParams,
		replay: "unsafe",
		execute: async (args, tenant) => {
			const deleted = store.deleteNote(tenant.tenantId, tenant.userId, args.noteId);
			if (!deleted) {
				return {
					isError: true,
					output: [{ type: "text", text: `Note "${args.noteId}" not found.` }],
				};
			}
			return {
				output: [{ type: "text", text: `Deleted note "${args.noteId}".` }],
				details: { noteId: args.noteId, deleted: true },
			};
		},
	});

	const reminderList = createTenantScopedTool({
		name: "personal_reminder_list",
		description: "List personal reminders filtered by status or dueBefore cutoff. Safe to replay.",
		parameters: ReminderListParams,
		replay: "safe",
		execute: async (args, tenant) => {
			const parsedBefore = parseTimestamp(args.dueBefore);
			if (!parsedBefore.ok) {
				return { isError: true, output: [{ type: "text", text: parsedBefore.error }] };
			}
			const reminders = store.listReminders(tenant.tenantId, tenant.userId, {
				...(args.status !== undefined ? { status: args.status } : {}),
				...(typeof parsedBefore.value === "number" ? { dueBefore: parsedBefore.value } : {}),
				...(args.limit !== undefined ? { limit: args.limit } : {}),
			});
			if (reminders.length === 0) {
				return {
					output: [{ type: "text", text: "No personal reminders matched the filter." }],
					details: { count: 0, ids: [] as string[] },
				};
			}
			return {
				output: [
					{
						type: "text",
						text: `Personal reminders (${reminders.length}):\n${reminders.map(formatReminderLine).join("\n")}`,
					},
				],
				details: { count: reminders.length, ids: reminders.map((r) => r.id) },
			};
		},
	});

	const reminderSet = createTenantScopedTool({
		name: "personal_reminder_set",
		description: "Create a personal reminder with a due date/time and optional recurrence rule.",
		parameters: ReminderSetParams,
		replay: "unsafe",
		execute: async (args, tenant) => {
			const parsedDue = parseTimestamp(args.dueAt);
			if (!parsedDue.ok || typeof parsedDue.value !== "number") {
				return {
					isError: true,
					output: [{ type: "text", text: parsedDue.ok ? "dueAt is required." : parsedDue.error }],
				};
			}
			try {
				const reminder = store.setReminder(tenant.tenantId, tenant.userId, {
					message: args.message,
					dueAt: parsedDue.value,
					...(args.recurrence !== undefined ? { recurrence: args.recurrence } : {}),
				});
				return {
					output: [{ type: "text", text: `Set reminder:\n${formatReminderLine(reminder)}` }],
					details: { reminderId: reminder.id, dueAt: reminder.dueAt },
				};
			} catch (error) {
				return {
					isError: true,
					output: [{ type: "text", text: error instanceof Error ? error.message : String(error) }],
				};
			}
		},
	});

	const reminderAck = createTenantScopedTool({
		name: "personal_reminder_ack",
		description: "Acknowledge (mark handled) a personal reminder by ID.",
		parameters: ReminderAckParams,
		replay: "unsafe",
		execute: async (args, tenant) => {
			const acked = store.acknowledgeReminder(tenant.tenantId, tenant.userId, args.reminderId);
			if (!acked) {
				return {
					isError: true,
					output: [{ type: "text", text: `Reminder "${args.reminderId}" not found.` }],
				};
			}
			return {
				output: [{ type: "text", text: `Acknowledged reminder:\n${formatReminderLine(acked)}` }],
				details: { reminderId: acked.id, status: acked.status },
			};
		},
	});

	const dailyBriefing = createTenantScopedTool({
		name: "personal_daily_briefing",
		description:
			"Return a concise daily briefing of overdue and open tasks, overdue and upcoming reminders, and pinned/recent notes. Safe to replay.",
		parameters: DailyBriefingParams,
		replay: "safe",
		execute: async (_args, tenant, api) => {
			const briefing = store.getDailyBriefing(tenant.tenantId, tenant.userId, api.now());
			const sections: string[] = [`# Daily Briefing (${formatIso(briefing.generatedAt)})`];

			sections.push(
				briefing.overdueTasks.length > 0
					? `## Overdue Tasks (${briefing.overdueTasks.length})\n${briefing.overdueTasks.map(formatTaskLine).join("\n")}`
					: "## Overdue Tasks (0)\nNone.",
			);
			sections.push(
				briefing.openTasks.length > 0
					? `## Open Tasks (${briefing.openTasks.length})\n${briefing.openTasks.map(formatTaskLine).join("\n")}`
					: "## Open Tasks (0)\nNone.",
			);
			sections.push(
				briefing.overdueReminders.length > 0
					? `## Overdue Reminders (${briefing.overdueReminders.length})\n${briefing.overdueReminders.map(formatReminderLine).join("\n")}`
					: "## Overdue Reminders (0)\nNone.",
			);
			sections.push(
				briefing.upcomingReminders.length > 0
					? `## Upcoming Reminders (${briefing.upcomingReminders.length})\n${briefing.upcomingReminders.map(formatReminderLine).join("\n")}`
					: "## Upcoming Reminders (0)\nNone.",
			);
			sections.push(
				briefing.pinnedNotes.length > 0
					? `## Pinned Notes (${briefing.pinnedNotes.length})\n${briefing.pinnedNotes.map(formatNoteSummary).join("\n")}`
					: "## Pinned Notes (0)\nNone.",
			);
			sections.push(
				briefing.recentNotes.length > 0
					? `## Recent Notes (${briefing.recentNotes.length})\n${briefing.recentNotes.map(formatNoteSummary).join("\n")}`
					: "## Recent Notes (0)\nNone.",
			);

			return {
				output: [{ type: "text", text: sections.join("\n\n") }],
				details: {
					openTasks: briefing.openTasks.length,
					overdueTasks: briefing.overdueTasks.length,
					overdueReminders: briefing.overdueReminders.length,
					upcomingReminders: briefing.upcomingReminders.length,
					pinnedNotes: briefing.pinnedNotes.length,
					recentNotes: briefing.recentNotes.length,
				},
			};
		},
	});

	return defineToolPack({
		name: "personal",
		description: "Tenant- and user-scoped personal assistant tasks, notes, reminders, and daily briefings.",
		tools: [
			taskList,
			taskCreate,
			taskUpdate,
			noteGet,
			noteSearch,
			noteSave,
			noteDelete,
			reminderList,
			reminderSet,
			reminderAck,
			dailyBriefing,
		],
	});
}
