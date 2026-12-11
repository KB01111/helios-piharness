import crypto from "node:crypto";
import type { AppDatabase } from "../../memory/db.js";
import { sanitizeMemoryText } from "../../memory/sanitize.js";
import type { ImprovementTarget } from "./candidate.js";

export interface ImprovementLesson {
	readonly id: string;
	readonly tenantId: string;
	readonly target: ImprovementTarget;
	readonly failurePattern: string;
	/** Winning guidance for this pattern (updated only by wins; may be "" if it has never won). */
	readonly lesson: string;
	/** Cautionary guidance from reverted/failed attempts (updated only by reversions; never overwrites `lesson`). */
	readonly cautionaryLesson: string;
	readonly evidenceSimIds: readonly string[];
	readonly winCount: number;
	readonly reversionCount: number;
	readonly createdAt: number;
	readonly updatedAt: number;
}

export interface RecordLessonInput {
	readonly tenantId: string;
	readonly target: ImprovementTarget;
	readonly failurePattern: string;
	readonly lesson: string;
	readonly outcome: "win" | "failed" | "reverted";
	readonly simId?: string;
	readonly nowMs?: number;
}

type LessonRow = {
	id: string;
	tenant_id: string;
	target: string;
	failure_pattern: string;
	lesson: string;
	/** Absent on rows read before migration v8 added the column. */
	cautionary_lesson?: string;
	evidence_sim_ids_json: string;
	win_count: number;
	reversion_count: number;
	created_at: number;
	updated_at: number;
};

function rowToLesson(row: LessonRow): ImprovementLesson {
	return {
		id: row.id,
		tenantId: row.tenant_id,
		target: row.target as ImprovementTarget,
		failurePattern: row.failure_pattern,
		lesson: row.lesson,
		cautionaryLesson: row.cautionary_lesson ?? "",
		evidenceSimIds: JSON.parse(row.evidence_sim_ids_json) as string[],
		winCount: Number(row.win_count),
		reversionCount: Number(row.reversion_count),
		createdAt: Number(row.created_at),
		updatedAt: Number(row.updated_at),
	};
}

function normalizePattern(raw: string): string {
	return raw.trim().toLowerCase().replace(/\s+/g, " ").slice(0, 240);
}

/**
 * Harnessing-level Recursion: Persistent Lesson Ledger (`improvement_lessons`).
 *
 * Distills evidence-backed lessons from BOTH accepted wins and failed/reverted
 * experiments so future `FastModelProposer` cycles improve their own diagnosis
 * strategy without repeating previously disproven approaches.
 */
export class LessonLedger {
	private readonly appDb: AppDatabase;
	private readonly now: () => number;

	constructor(appDb: AppDatabase, options?: { readonly now?: () => number }) {
		this.appDb = appDb;
		this.now = options?.now ?? (() => Date.now());
	}

	recordOutcome(input: RecordLessonInput): ImprovementLesson {
		const ts = input.nowMs ?? this.now();
		const pattern = normalizePattern(input.failurePattern);
		const cleanLesson = sanitizeMemoryText(input.lesson, { maxChars: 500 }).text || input.lesson.trim().slice(0, 500);
		const winInc = input.outcome === "win" ? 1 : 0;
		const revInc = input.outcome === "win" ? 0 : 1;

		return this.appDb.transaction(() => {
			const existing = this.appDb.db
				.prepare(
					`SELECT * FROM improvement_lessons
					 WHERE tenant_id = ? AND target = ? AND failure_pattern = ?
					 LIMIT 1`,
				)
				.get(input.tenantId, input.target, pattern) as LessonRow | undefined;

			if (existing) {
				const simIds = new Set<string>(JSON.parse(existing.evidence_sim_ids_json) as string[]);
				if (input.simId) simIds.add(input.simId);
				const nextWin = Number(existing.win_count) + winInc;
				const nextRev = Number(existing.reversion_count) + revInc;
				// Wins update the winning text only; reversions/failures update the cautionary
				// text only, so a reverted experiment never overwrites what previously won.
				const nextLesson = input.outcome === "win" ? cleanLesson : existing.lesson;
				const nextCautionary = input.outcome === "win" ? (existing.cautionary_lesson ?? "") : cleanLesson;

				this.appDb.db
					.prepare(
						`UPDATE improvement_lessons
						 SET lesson = ?, cautionary_lesson = ?, evidence_sim_ids_json = ?, win_count = ?, reversion_count = ?, updated_at = ?
						 WHERE id = ?`,
					)
					.run(nextLesson, nextCautionary, JSON.stringify(Array.from(simIds)), nextWin, nextRev, ts, existing.id);

				const updated = this.appDb.db
					.prepare("SELECT * FROM improvement_lessons WHERE id = ?")
					.get(existing.id) as LessonRow;
				return rowToLesson(updated);
			}

			const id = `les_${crypto.randomUUID()}`;
			const evidenceSimIds = input.simId ? [input.simId] : [];
			const initialLesson = input.outcome === "win" ? cleanLesson : "";
			const initialCautionary = input.outcome === "win" ? "" : cleanLesson;
			this.appDb.db
				.prepare(
					`INSERT INTO improvement_lessons (
						id, tenant_id, target, failure_pattern, lesson, cautionary_lesson,
						evidence_sim_ids_json, win_count, reversion_count, created_at, updated_at
					) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
				)
				.run(
					id,
					input.tenantId,
					input.target,
					pattern,
					initialLesson,
					initialCautionary,
					JSON.stringify(evidenceSimIds),
					winInc,
					revInc,
					ts,
					ts,
				);

			return {
				id,
				tenantId: input.tenantId,
				target: input.target,
				failurePattern: pattern,
				lesson: initialLesson,
				cautionaryLesson: initialCautionary,
				evidenceSimIds,
				winCount: winInc,
				reversionCount: revInc,
				createdAt: ts,
				updatedAt: ts,
			};
		});
	}

	list(filter?: {
		readonly tenantId?: string;
		readonly target?: ImprovementTarget;
		readonly limit?: number;
		/** `winning`: win_count > 0 and not outweighed by reversions. `cautionary`: reversion_count > 0. */
		readonly kind?: "winning" | "cautionary";
		readonly minWins?: number;
		readonly minReversions?: number;
	}): ImprovementLesson[] {
		const clauses: string[] = [];
		const params: (string | number)[] = [];
		if (filter?.tenantId) {
			clauses.push("(tenant_id = ? OR tenant_id = '*')");
			params.push(filter.tenantId);
		}
		if (filter?.target) {
			clauses.push("target = ?");
			params.push(filter.target);
		}
		if (filter?.kind === "winning") {
			clauses.push("win_count > 0", "win_count >= reversion_count");
		} else if (filter?.kind === "cautionary") {
			clauses.push("reversion_count > 0");
		}
		if (filter?.minWins !== undefined) {
			clauses.push("win_count >= ?");
			params.push(filter.minWins);
		}
		if (filter?.minReversions !== undefined) {
			clauses.push("reversion_count >= ?");
			params.push(filter.minReversions);
		}
		const where = clauses.length > 0 ? `WHERE ${clauses.join(" AND ")}` : "";
		const orderBy =
			filter?.kind === "cautionary"
				? "reversion_count DESC, updated_at DESC, id ASC"
				: "win_count DESC, updated_at DESC, id ASC";
		params.push(Math.max(1, Math.min(filter?.limit ?? 100, 500)));
		const rows = this.appDb.db
			.prepare(
				`SELECT * FROM improvement_lessons
				 ${where}
				 ORDER BY ${orderBy}
				 LIMIT ?`,
			)
			.all(...params) as LessonRow[];
		return rows.map(rowToLesson);
	}

	getRelevantLessons(
		tenantId: string,
		target: ImprovementTarget,
		options?: { readonly limit?: number },
	): { readonly winning: readonly ImprovementLesson[]; readonly cautionary: readonly ImprovementLesson[] } {
		const limit = Math.max(1, Math.min(options?.limit ?? 6, 20));
		// Query each kind with its own limit and ordering: a small limit must never let
		// winning rows starve cautionary rows (or vice versa) out of a shared result set.
		return {
			winning: this.list({ tenantId, target, kind: "winning", minWins: 1, limit }),
			cautionary: this.list({ tenantId, target, kind: "cautionary", minReversions: 1, limit }),
		};
	}
}
