import { randomUUID } from "node:crypto";
import type { DatabaseSync } from "node:sqlite";

export type PersonalTaskStatus = "open" | "in_progress" | "done" | "cancelled";
export type PersonalTaskPriority = "low" | "medium" | "high" | "urgent";
export type PersonalReminderStatus = "pending" | "acknowledged" | "cancelled";

export interface PersonalTask {
	readonly id: string;
	readonly tenantId: string;
	readonly userId: string;
	readonly title: string;
	readonly notes?: string;
	readonly status: PersonalTaskStatus;
	readonly priority: PersonalTaskPriority;
	readonly dueAt?: number;
	readonly tags: readonly string[];
	readonly createdAt: number;
	readonly updatedAt: number;
}

export interface PersonalNote {
	readonly id: string;
	readonly tenantId: string;
	readonly userId: string;
	readonly title: string;
	readonly body: string;
	readonly tags: readonly string[];
	readonly pinned: boolean;
	readonly createdAt: number;
	readonly updatedAt: number;
}

export interface PersonalReminder {
	readonly id: string;
	readonly tenantId: string;
	readonly userId: string;
	readonly message: string;
	readonly dueAt: number;
	readonly recurrence?: string;
	readonly status: PersonalReminderStatus;
	readonly createdAt: number;
	readonly updatedAt: number;
}

export interface DailyBriefing {
	readonly generatedAt: number;
	readonly openTasks: readonly PersonalTask[];
	readonly overdueTasks: readonly PersonalTask[];
	readonly upcomingReminders: readonly PersonalReminder[];
	readonly overdueReminders: readonly PersonalReminder[];
	readonly pinnedNotes: readonly PersonalNote[];
	readonly recentNotes: readonly PersonalNote[];
}

export interface CreatePersonalTaskInput {
	readonly title: string;
	readonly notes?: string;
	readonly status?: PersonalTaskStatus;
	readonly priority?: PersonalTaskPriority;
	readonly dueAt?: number;
	readonly tags?: readonly string[];
}

export interface ListPersonalTasksFilter {
	readonly status?: PersonalTaskStatus;
	readonly priority?: PersonalTaskPriority;
	readonly tag?: string;
	readonly limit?: number;
}

export interface UpdatePersonalTaskPatch {
	readonly status?: PersonalTaskStatus;
	readonly title?: string;
	readonly notes?: string | null;
	readonly priority?: PersonalTaskPriority;
	readonly dueAt?: number | null;
	readonly tags?: readonly string[];
}

export interface SavePersonalNoteInput {
	readonly id?: string;
	readonly title: string;
	readonly body: string;
	readonly tags?: readonly string[];
	readonly pinned?: boolean;
}

export interface SearchPersonalNotesFilter {
	readonly query?: string;
	readonly tag?: string;
	readonly pinnedOnly?: boolean;
	readonly limit?: number;
}

export interface SetPersonalReminderInput {
	readonly message: string;
	readonly dueAt: number;
	readonly recurrence?: string;
}

export interface ListPersonalRemindersFilter {
	readonly status?: PersonalReminderStatus;
	readonly dueBefore?: number;
	readonly limit?: number;
}

export interface SqlitePersonalStoreOptions {
	readonly now?: () => number;
}

const DAY_MS = 86_400_000;

/**
 * Next due time for a recurring reminder after it fires. Returns `undefined` for an
 * unknown rule so the caller can fall back to acknowledging it.
 */
function nextRecurrenceDue(dueAt: number, recurrence: string, nowMs: number): number | undefined {
	const rule = recurrence.trim().toLowerCase();
	const advance = (from: number): number => {
		switch (rule) {
			case "daily":
				return from + DAY_MS;
			case "weekly":
				return from + 7 * DAY_MS;
			case "weekdays": {
				let next = from + DAY_MS;
				while (new Date(next).getUTCDay() % 6 === 0) next += DAY_MS;
				return next;
			}
			default:
				return from;
		}
	};
	if (rule !== "daily" && rule !== "weekly" && rule !== "weekdays") return undefined;
	let next = advance(dueAt);
	// A long-dormant recurring reminder may be several periods behind; catch up to the future.
	for (let i = 0; i < 1000 && next <= nowMs; i += 1) next = advance(next);
	return next;
}

function normalizeTags(tags?: readonly string[]): string[] {
	if (!tags || tags.length === 0) return [];
	const seen = new Set<string>();
	const result: string[] = [];
	for (const raw of tags) {
		const cleaned = raw.trim().slice(0, 64);
		if (!cleaned) continue;
		const key = cleaned.toLowerCase();
		if (seen.has(key)) continue;
		seen.add(key);
		result.push(cleaned);
		if (result.length >= 20) break;
	}
	return result;
}

function parseTagsJson(raw: unknown): string[] {
	if (typeof raw !== "string") return [];
	try {
		const parsed = JSON.parse(raw);
		if (!Array.isArray(parsed)) return [];
		return parsed.filter((item): item is string => typeof item === "string" && item.trim().length > 0);
	} catch {
		return [];
	}
}

function assertScope(tenantId: string, userId: string): void {
	if (!tenantId || tenantId.trim().length === 0) {
		throw new Error("tenantId must be a non-empty string");
	}
	if (!userId || userId.trim().length === 0) {
		throw new Error("userId must be a non-empty string");
	}
}

function mapTaskRow(row: Record<string, unknown>): PersonalTask {
	return {
		id: String(row.id),
		tenantId: String(row.tenant_id),
		userId: String(row.user_id),
		title: String(row.title),
		...(typeof row.notes === "string" ? { notes: row.notes } : {}),
		status: String(row.status) as PersonalTaskStatus,
		priority: String(row.priority) as PersonalTaskPriority,
		...(typeof row.due_at === "number" ? { dueAt: row.due_at } : {}),
		tags: parseTagsJson(row.tags_json),
		createdAt: Number(row.created_at),
		updatedAt: Number(row.updated_at),
	};
}

function mapNoteRow(row: Record<string, unknown>): PersonalNote {
	return {
		id: String(row.id),
		tenantId: String(row.tenant_id),
		userId: String(row.user_id),
		title: String(row.title),
		body: String(row.body),
		tags: parseTagsJson(row.tags_json),
		pinned: Number(row.pinned) !== 0,
		createdAt: Number(row.created_at),
		updatedAt: Number(row.updated_at),
	};
}

function mapReminderRow(row: Record<string, unknown>): PersonalReminder {
	return {
		id: String(row.id),
		tenantId: String(row.tenant_id),
		userId: String(row.user_id),
		message: String(row.message),
		dueAt: Number(row.due_at),
		...(typeof row.recurrence === "string" ? { recurrence: row.recurrence } : {}),
		status: String(row.status) as PersonalReminderStatus,
		createdAt: Number(row.created_at),
		updatedAt: Number(row.updated_at),
	};
}

/**
 * SQLite-backed personal assistant store for tasks, notes, reminders, and daily briefings.
 *
 * Security invariant: every query and mutation strictly filters by `tenant_id = ? AND user_id = ?`.
 * Shares `AppDatabase`'s `DatabaseSync` connection (tables created in migration v6).
 */
export class SqlitePersonalStore {
	private readonly db: DatabaseSync;
	private readonly now: () => number;

	constructor(db: DatabaseSync, options?: SqlitePersonalStoreOptions) {
		this.db = db;
		this.now = options?.now ?? (() => Date.now());
	}

	// ── Tasks ────────────────────────────────────────────────────────────────

	createTask(tenantId: string, userId: string, input: CreatePersonalTaskInput): PersonalTask {
		assertScope(tenantId, userId);
		const title = input.title.trim();
		if (!title) {
			throw new Error("Task title must be non-empty");
		}
		const id = `tsk_${randomUUID().replace(/-/g, "").slice(0, 12)}`;
		const ts = this.now();
		const status: PersonalTaskStatus = input.status ?? "open";
		const priority: PersonalTaskPriority = input.priority ?? "medium";
		const tags = normalizeTags(input.tags);
		const notes = input.notes !== undefined ? input.notes.trim() : null;
		const dueAt = input.dueAt !== undefined && Number.isFinite(input.dueAt) ? Math.trunc(input.dueAt) : null;

		this.db
			.prepare(
				`INSERT INTO personal_tasks
					(id, tenant_id, user_id, title, notes, status, priority, due_at, tags_json, created_at, updated_at)
				 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			)
			.run(id, tenantId, userId, title, notes, status, priority, dueAt, JSON.stringify(tags), ts, ts);

		return {
			id,
			tenantId,
			userId,
			title,
			...(notes !== null ? { notes } : {}),
			status,
			priority,
			...(dueAt !== null ? { dueAt } : {}),
			tags,
			createdAt: ts,
			updatedAt: ts,
		};
	}

	getTask(tenantId: string, userId: string, taskId: string): PersonalTask | undefined {
		assertScope(tenantId, userId);
		const row = this.db
			.prepare(
				`SELECT id, tenant_id, user_id, title, notes, status, priority, due_at, tags_json, created_at, updated_at
				 FROM personal_tasks
				 WHERE id = ? AND tenant_id = ? AND user_id = ?`,
			)
			.get(taskId, tenantId, userId) as Record<string, unknown> | undefined;
		return row ? mapTaskRow(row) : undefined;
	}

	listTasks(tenantId: string, userId: string, filter?: ListPersonalTasksFilter): PersonalTask[] {
		assertScope(tenantId, userId);
		const clauses = ["tenant_id = ?", "user_id = ?"];
		const params: Array<string | number> = [tenantId, userId];

		if (filter?.status !== undefined) {
			clauses.push("status = ?");
			params.push(filter.status);
		}
		if (filter?.priority !== undefined) {
			clauses.push("priority = ?");
			params.push(filter.priority);
		}

		const limit = Math.max(1, Math.min(200, filter?.limit ?? 50));
		const tagFilter = filter?.tag?.trim().toLowerCase();
		const sqlLimit = tagFilter ? Math.min(500, limit * 5) : limit;
		params.push(sqlLimit);

		const rows = this.db
			.prepare(
				`SELECT id, tenant_id, user_id, title, notes, status, priority, due_at, tags_json, created_at, updated_at
				 FROM personal_tasks
				 WHERE ${clauses.join(" AND ")}
				 ORDER BY CASE WHEN due_at IS NULL THEN 1 ELSE 0 END ASC, due_at ASC, updated_at DESC
				 LIMIT ?`,
			)
			.all(...params) as Array<Record<string, unknown>>;

		let tasks = rows.map(mapTaskRow);
		if (tagFilter) {
			tasks = tasks.filter((task) => task.tags.some((t) => t.toLowerCase() === tagFilter)).slice(0, limit);
		}
		return tasks;
	}

	updateTask(
		tenantId: string,
		userId: string,
		taskId: string,
		patch: UpdatePersonalTaskPatch,
	): PersonalTask | undefined {
		assertScope(tenantId, userId);
		const existing = this.getTask(tenantId, userId, taskId);
		if (!existing) return undefined;

		const nextTitle = patch.title !== undefined ? patch.title.trim() : existing.title;
		if (!nextTitle) {
			throw new Error("Task title must be non-empty");
		}
		const nextNotes =
			patch.notes === null ? null : patch.notes !== undefined ? patch.notes.trim() : (existing.notes ?? null);
		const nextStatus = patch.status ?? existing.status;
		const nextPriority = patch.priority ?? existing.priority;
		const nextDueAt =
			patch.dueAt === null
				? null
				: patch.dueAt !== undefined && Number.isFinite(patch.dueAt)
					? Math.trunc(patch.dueAt)
					: (existing.dueAt ?? null);
		const nextTags = patch.tags !== undefined ? normalizeTags(patch.tags) : [...existing.tags];
		const updatedAt = this.now();

		this.db
			.prepare(
				`UPDATE personal_tasks
				 SET title = ?, notes = ?, status = ?, priority = ?, due_at = ?, tags_json = ?, updated_at = ?
				 WHERE id = ? AND tenant_id = ? AND user_id = ?`,
			)
			.run(
				nextTitle,
				nextNotes,
				nextStatus,
				nextPriority,
				nextDueAt,
				JSON.stringify(nextTags),
				updatedAt,
				taskId,
				tenantId,
				userId,
			);

		return {
			id: existing.id,
			tenantId,
			userId,
			title: nextTitle,
			...(nextNotes !== null ? { notes: nextNotes } : {}),
			status: nextStatus,
			priority: nextPriority,
			...(nextDueAt !== null ? { dueAt: nextDueAt } : {}),
			tags: nextTags,
			createdAt: existing.createdAt,
			updatedAt,
		};
	}

	deleteTask(tenantId: string, userId: string, taskId: string): boolean {
		assertScope(tenantId, userId);
		const result = this.db
			.prepare("DELETE FROM personal_tasks WHERE id = ? AND tenant_id = ? AND user_id = ?")
			.run(taskId, tenantId, userId);
		return Number(result.changes) > 0;
	}

	// ── Notes ────────────────────────────────────────────────────────────────

	saveNote(tenantId: string, userId: string, input: SavePersonalNoteInput): PersonalNote {
		assertScope(tenantId, userId);
		const title = input.title.trim();
		const body = input.body.trim();
		if (!title) {
			throw new Error("Note title must be non-empty");
		}
		if (!body) {
			throw new Error("Note body must be non-empty");
		}
		const ts = this.now();
		const tags = normalizeTags(input.tags);

		if (input.id) {
			const trimmedId = input.id.trim();
			const existing = this.getNote(tenantId, userId, trimmedId);
			if (existing) {
				const pinned = input.pinned ?? existing.pinned;
				const nextTags = input.tags !== undefined ? tags : [...existing.tags];
				this.db
					.prepare(
						`UPDATE personal_notes
						 SET title = ?, body = ?, tags_json = ?, pinned = ?, updated_at = ?
						 WHERE id = ? AND tenant_id = ? AND user_id = ?`,
					)
					.run(title, body, JSON.stringify(nextTags), pinned ? 1 : 0, ts, trimmedId, tenantId, userId);
				return {
					id: trimmedId,
					tenantId,
					userId,
					title,
					body,
					tags: nextTags,
					pinned,
					createdAt: existing.createdAt,
					updatedAt: ts,
				};
			}

			// Never overwrite or reveal a note owned by another tenant/user.
			const taken = this.db.prepare("SELECT 1 AS ok FROM personal_notes WHERE id = ?").get(trimmedId);
			if (taken) {
				throw new Error(`Note "${trimmedId}" not found`);
			}

			const pinned = input.pinned ?? false;
			this.db
				.prepare(
					`INSERT INTO personal_notes
						(id, tenant_id, user_id, title, body, tags_json, pinned, created_at, updated_at)
					 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
				)
				.run(trimmedId, tenantId, userId, title, body, JSON.stringify(tags), pinned ? 1 : 0, ts, ts);
			return {
				id: trimmedId,
				tenantId,
				userId,
				title,
				body,
				tags,
				pinned,
				createdAt: ts,
				updatedAt: ts,
			};
		}

		const id = `note_${randomUUID().replace(/-/g, "").slice(0, 12)}`;
		const pinned = input.pinned ?? false;
		this.db
			.prepare(
				`INSERT INTO personal_notes
					(id, tenant_id, user_id, title, body, tags_json, pinned, created_at, updated_at)
				 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			)
			.run(id, tenantId, userId, title, body, JSON.stringify(tags), pinned ? 1 : 0, ts, ts);

		return {
			id,
			tenantId,
			userId,
			title,
			body,
			tags,
			pinned,
			createdAt: ts,
			updatedAt: ts,
		};
	}

	getNote(tenantId: string, userId: string, noteId: string): PersonalNote | undefined {
		assertScope(tenantId, userId);
		const row = this.db
			.prepare(
				`SELECT id, tenant_id, user_id, title, body, tags_json, pinned, created_at, updated_at
				 FROM personal_notes
				 WHERE id = ? AND tenant_id = ? AND user_id = ?`,
			)
			.get(noteId, tenantId, userId) as Record<string, unknown> | undefined;
		return row ? mapNoteRow(row) : undefined;
	}

	searchNotes(tenantId: string, userId: string, filter?: SearchPersonalNotesFilter): PersonalNote[] {
		assertScope(tenantId, userId);
		const clauses = ["tenant_id = ?", "user_id = ?"];
		const params: Array<string | number> = [tenantId, userId];

		if (filter?.pinnedOnly) {
			clauses.push("pinned = 1");
		}

		const query = filter?.query?.trim().toLowerCase();
		const tagFilter = filter?.tag?.trim().toLowerCase();
		const limit = Math.max(1, Math.min(100, filter?.limit ?? 20));
		const sqlLimit = query || tagFilter ? 500 : limit;
		params.push(sqlLimit);

		const rows = this.db
			.prepare(
				`SELECT id, tenant_id, user_id, title, body, tags_json, pinned, created_at, updated_at
				 FROM personal_notes
				 WHERE ${clauses.join(" AND ")}
				 ORDER BY pinned DESC, updated_at DESC
				 LIMIT ?`,
			)
			.all(...params) as Array<Record<string, unknown>>;

		let notes = rows.map(mapNoteRow);
		if (tagFilter) {
			notes = notes.filter((note) => note.tags.some((t) => t.toLowerCase() === tagFilter));
		}
		if (query) {
			const terms = query.split(/\s+/).filter((t) => t.length > 0);
			notes = notes.filter((note) => {
				const haystack = `${note.title}\n${note.body}\n${note.tags.join(" ")}`.toLowerCase();
				return terms.every((term) => haystack.includes(term));
			});
		}
		return notes.slice(0, limit);
	}

	deleteNote(tenantId: string, userId: string, noteId: string): boolean {
		assertScope(tenantId, userId);
		const result = this.db
			.prepare("DELETE FROM personal_notes WHERE id = ? AND tenant_id = ? AND user_id = ?")
			.run(noteId, tenantId, userId);
		return Number(result.changes) > 0;
	}

	// ── Reminders ────────────────────────────────────────────────────────────

	setReminder(tenantId: string, userId: string, input: SetPersonalReminderInput): PersonalReminder {
		assertScope(tenantId, userId);
		const message = input.message.trim();
		if (!message) {
			throw new Error("Reminder message must be non-empty");
		}
		if (!Number.isFinite(input.dueAt)) {
			throw new Error("Reminder dueAt must be a valid timestamp");
		}
		const id = `rem_${randomUUID().replace(/-/g, "").slice(0, 12)}`;
		const ts = this.now();
		const dueAt = Math.trunc(input.dueAt);
		const recurrence = input.recurrence?.trim() ? input.recurrence.trim() : null;
		const status: PersonalReminderStatus = "pending";

		this.db
			.prepare(
				`INSERT INTO personal_reminders
					(id, tenant_id, user_id, message, due_at, recurrence, status, created_at, updated_at)
				 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			)
			.run(id, tenantId, userId, message, dueAt, recurrence, status, ts, ts);

		return {
			id,
			tenantId,
			userId,
			message,
			dueAt,
			...(recurrence !== null ? { recurrence } : {}),
			status,
			createdAt: ts,
			updatedAt: ts,
		};
	}

	getReminder(tenantId: string, userId: string, reminderId: string): PersonalReminder | undefined {
		assertScope(tenantId, userId);
		const row = this.db
			.prepare(
				`SELECT id, tenant_id, user_id, message, due_at, recurrence, status, created_at, updated_at
				 FROM personal_reminders
				 WHERE id = ? AND tenant_id = ? AND user_id = ?`,
			)
			.get(reminderId, tenantId, userId) as Record<string, unknown> | undefined;
		return row ? mapReminderRow(row) : undefined;
	}

	listReminders(tenantId: string, userId: string, filter?: ListPersonalRemindersFilter): PersonalReminder[] {
		assertScope(tenantId, userId);
		const clauses = ["tenant_id = ?", "user_id = ?"];
		const params: Array<string | number> = [tenantId, userId];

		if (filter?.status !== undefined) {
			clauses.push("status = ?");
			params.push(filter.status);
		}
		if (filter?.dueBefore !== undefined && Number.isFinite(filter.dueBefore)) {
			clauses.push("due_at <= ?");
			params.push(Math.trunc(filter.dueBefore));
		}

		const limit = Math.max(1, Math.min(200, filter?.limit ?? 50));
		params.push(limit);

		const rows = this.db
			.prepare(
				`SELECT id, tenant_id, user_id, message, due_at, recurrence, status, created_at, updated_at
				 FROM personal_reminders
				 WHERE ${clauses.join(" AND ")}
				 ORDER BY due_at ASC, created_at ASC
				 LIMIT ?`,
			)
			.all(...params) as Array<Record<string, unknown>>;

		return rows.map(mapReminderRow);
	}

	acknowledgeReminder(tenantId: string, userId: string, reminderId: string): PersonalReminder | undefined {
		assertScope(tenantId, userId);
		const existing = this.getReminder(tenantId, userId, reminderId);
		if (!existing) return undefined;

		const updatedAt = this.now();
		const nextDue = existing.recurrence ? nextRecurrenceDue(existing.dueAt, existing.recurrence, updatedAt) : undefined;
		if (nextDue !== undefined) {
			// Recurring reminders stay pending and roll forward instead of disappearing.
			this.db
				.prepare(
					`UPDATE personal_reminders
					 SET status = 'pending', due_at = ?, updated_at = ?
					 WHERE id = ? AND tenant_id = ? AND user_id = ?`,
				)
				.run(nextDue, updatedAt, reminderId, tenantId, userId);
			return {
				...existing,
				dueAt: nextDue,
				status: "pending",
				updatedAt,
			};
		}

		this.db
			.prepare(
				`UPDATE personal_reminders
				 SET status = 'acknowledged', updated_at = ?
				 WHERE id = ? AND tenant_id = ? AND user_id = ?`,
			)
			.run(updatedAt, reminderId, tenantId, userId);

		return {
			...existing,
			status: "acknowledged",
			updatedAt,
		};
	}

	deleteReminder(tenantId: string, userId: string, reminderId: string): boolean {
		assertScope(tenantId, userId);
		const result = this.db
			.prepare("DELETE FROM personal_reminders WHERE id = ? AND tenant_id = ? AND user_id = ?")
			.run(reminderId, tenantId, userId);
		return Number(result.changes) > 0;
	}

	// ── Daily Briefing ───────────────────────────────────────────────────────

	getDailyBriefing(tenantId: string, userId: string, nowMs?: number): DailyBriefing {
		assertScope(tenantId, userId);
		const now = nowMs ?? this.now();

		const openTaskRows = this.db
			.prepare(
				`SELECT id, tenant_id, user_id, title, notes, status, priority, due_at, tags_json, created_at, updated_at
				 FROM personal_tasks
				 WHERE tenant_id = ? AND user_id = ? AND status IN ('open', 'in_progress')
				 ORDER BY CASE WHEN due_at IS NULL THEN 1 ELSE 0 END ASC, due_at ASC, updated_at DESC
				 LIMIT 25`,
			)
			.all(tenantId, userId) as Array<Record<string, unknown>>;
		const openTasks = openTaskRows.map(mapTaskRow);
		const overdueTasks = openTasks.filter((t) => t.dueAt !== undefined && t.dueAt <= now);

		// Fetch a generous window before partitioning so overdue items are never crowded out
		// by the list cap; `listReminders` clamps the requested limit to 200.
		const pendingReminders = this.listReminders(tenantId, userId, { status: "pending", limit: 200 });
		const overdueReminders = pendingReminders.filter((r) => r.dueAt <= now);
		const upcomingReminders = pendingReminders.filter((r) => r.dueAt > now).slice(0, 20);

		const pinnedNotes = this.searchNotes(tenantId, userId, { pinnedOnly: true, limit: 10 });
		const recentNotes = this.searchNotes(tenantId, userId, { limit: 10 });

		return {
			generatedAt: now,
			openTasks,
			overdueTasks,
			upcomingReminders,
			overdueReminders,
			pinnedNotes,
			recentNotes,
		};
	}
}
