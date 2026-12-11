import crypto from "node:crypto";
import type { DatabaseSync } from "node:sqlite";

export interface ToolIdempotencyKey {
	readonly tenantId: string;
	readonly conversationId: string;
	readonly callId: string;
	readonly toolName: string;
	readonly argsHash: string;
}

export type ToolIdempotencyStatus = "in_flight" | "committed";

export interface ToolIdempotencyRecord<TResult = unknown> extends ToolIdempotencyKey {
	readonly status: ToolIdempotencyStatus;
	readonly result?: TResult;
	readonly createdAt: number;
	readonly expiresAt: number;
}

export type ToolIdempotencyClaimResult<TResult = unknown> =
	| { readonly kind: "claimed" }
	| { readonly kind: "committed"; readonly result: TResult; readonly createdAt: number }
	| { readonly kind: "in_flight"; readonly createdAt: number };

export interface ToolIdempotencyLedgerOptions {
	readonly now?: () => number;
	/** Default TTL for ledger entries in milliseconds. Default: 24 hours. */
	readonly ttlMs?: number;
}

const DEFAULT_TTL_MS = 24 * 60 * 60 * 1000;

/** Deterministic JSON serialization with recursively sorted object keys. */
export function canonicalJson(value: unknown): string {
	if (value === null || typeof value !== "object") {
		return JSON.stringify(value);
	}
	if (Array.isArray(value)) {
		return `[${value.map((item) => canonicalJson(item)).join(",")}]`;
	}
	const record = value as Record<string, unknown>;
	const keys = Object.keys(record).sort();
	const parts: string[] = [];
	for (const key of keys) {
		const v = record[key];
		if (v === undefined) continue;
		parts.push(`${JSON.stringify(key)}:${canonicalJson(v)}`);
	}
	return `{${parts.join(",")}}`;
}

/** Deterministic SHA-256 hash of canonicalized tool arguments. */
export function hashToolArgs(args: unknown): string {
	return crypto.createHash("sha256").update(canonicalJson(args ?? {})).digest("hex");
}

type LedgerRow = {
	status: string;
	result_json: string | null;
	created_at: number;
	expires_at: number;
};

/**
 * SQLite-backed generic tool-execution idempotency ledger (`tool_idempotency_ledger`).
 *
 * Guards `replay: "unsafe"` and mutating MCP tools that do not manage their own
 * custom idempotency document:
 * - First execution atomically claims an `in_flight` row.
 * - Normal completion commits `result_json` (`status = 'committed'`).
 * - Replay of a committed call short-circuits with the cached result.
 * - Replay of an `in_flight` call (from a crashed worker) blocks with a recovery diagnostic.
 */
export class ToolIdempotencyLedger {
	private readonly db: DatabaseSync;
	private readonly now: () => number;
	private readonly ttlMs: number;

	constructor(db: DatabaseSync, options?: ToolIdempotencyLedgerOptions) {
		this.db = db;
		this.now = options?.now ?? (() => Date.now());
		this.ttlMs =
			typeof options?.ttlMs === "number" && Number.isFinite(options.ttlMs) && options.ttlMs > 0
				? options.ttlMs
				: DEFAULT_TTL_MS;
	}

	claim<TResult = unknown>(key: ToolIdempotencyKey, nowMs?: number): ToolIdempotencyClaimResult<TResult> {
		const ts = nowMs ?? this.now();
		const expiresAt = ts + this.ttlMs;

		const existing = this.db
			.prepare(
				`SELECT status, result_json, created_at, expires_at
				 FROM tool_idempotency_ledger
				 WHERE tenant_id = ? AND conversation_id = ? AND call_id = ? AND tool_name = ? AND args_hash = ?`,
			)
			.get(key.tenantId, key.conversationId, key.callId, key.toolName, key.argsHash) as LedgerRow | undefined;

		if (existing && Number(existing.expires_at) > ts) {
			if (existing.status === "committed" && existing.result_json !== null) {
				try {
					return {
						kind: "committed",
						result: JSON.parse(existing.result_json) as TResult,
						createdAt: Number(existing.created_at),
					};
				} catch {
					// Corrupted JSON falls through to in_flight recovery block rather than silently double-executing.
					return { kind: "in_flight", createdAt: Number(existing.created_at) };
				}
			}
			return { kind: "in_flight", createdAt: Number(existing.created_at) };
		}

		this.db
			.prepare(
				`INSERT INTO tool_idempotency_ledger (
					tenant_id, conversation_id, call_id, tool_name, args_hash,
					status, result_json, created_at, expires_at
				) VALUES (?, ?, ?, ?, ?, 'in_flight', NULL, ?, ?)
				ON CONFLICT(tenant_id, conversation_id, call_id, tool_name, args_hash) DO UPDATE SET
					status = 'in_flight',
					result_json = NULL,
					created_at = excluded.created_at,
					expires_at = excluded.expires_at`,
			)
			.run(key.tenantId, key.conversationId, key.callId, key.toolName, key.argsHash, ts, expiresAt);

		return { kind: "claimed" };
	}

	commit(key: ToolIdempotencyKey, result: unknown, nowMs?: number): void {
		const ts = nowMs ?? this.now();
		const expiresAt = ts + this.ttlMs;
		const serialized = JSON.stringify(result);

		this.db
			.prepare(
				`INSERT INTO tool_idempotency_ledger (
					tenant_id, conversation_id, call_id, tool_name, args_hash,
					status, result_json, created_at, expires_at
				) VALUES (?, ?, ?, ?, ?, 'committed', ?, ?, ?)
				ON CONFLICT(tenant_id, conversation_id, call_id, tool_name, args_hash) DO UPDATE SET
					status = 'committed',
					result_json = excluded.result_json,
					expires_at = excluded.expires_at`,
			)
			.run(key.tenantId, key.conversationId, key.callId, key.toolName, key.argsHash, serialized, ts, expiresAt);
	}

	getCommitted<TResult = unknown>(key: ToolIdempotencyKey, nowMs?: number): TResult | undefined {
		const ts = nowMs ?? this.now();
		const row = this.db
			.prepare(
				`SELECT status, result_json, expires_at
				 FROM tool_idempotency_ledger
				 WHERE tenant_id = ? AND conversation_id = ? AND call_id = ? AND tool_name = ? AND args_hash = ?`,
			)
			.get(key.tenantId, key.conversationId, key.callId, key.toolName, key.argsHash) as
			| { status: string; result_json: string | null; expires_at: number }
			| undefined;

		if (!row || row.status !== "committed" || row.result_json === null || Number(row.expires_at) <= ts) {
			return undefined;
		}
		try {
			return JSON.parse(row.result_json) as TResult;
		} catch {
			return undefined;
		}
	}

	/** Removes an `in_flight` claim when a tool never started executing (e.g. validation rejection). */
	releaseInFlight(key: ToolIdempotencyKey): void {
		this.db
			.prepare(
				`DELETE FROM tool_idempotency_ledger
				 WHERE tenant_id = ? AND conversation_id = ? AND call_id = ? AND tool_name = ? AND args_hash = ?
				   AND status = 'in_flight'`,
			)
			.run(key.tenantId, key.conversationId, key.callId, key.toolName, key.argsHash);
	}

	get(key: ToolIdempotencyKey): ToolIdempotencyRecord | undefined {
		const row = this.db
			.prepare(
				`SELECT status, result_json, created_at, expires_at
				 FROM tool_idempotency_ledger
				 WHERE tenant_id = ? AND conversation_id = ? AND call_id = ? AND tool_name = ? AND args_hash = ?`,
			)
			.get(key.tenantId, key.conversationId, key.callId, key.toolName, key.argsHash) as LedgerRow | undefined;
		if (!row) return undefined;
		let parsed: unknown;
		if (row.result_json !== null) {
			try {
				parsed = JSON.parse(row.result_json);
			} catch {
				parsed = undefined;
			}
		}
		return {
			...key,
			status: row.status as ToolIdempotencyStatus,
			...(parsed !== undefined ? { result: parsed } : {}),
			createdAt: Number(row.created_at),
			expiresAt: Number(row.expires_at),
		};
	}

	pruneExpired(nowMs?: number, limit = 1000): number {
		const ts = nowMs ?? this.now();
		const res = this.db
			.prepare(
				`DELETE FROM tool_idempotency_ledger
				 WHERE rowid IN (SELECT rowid FROM tool_idempotency_ledger WHERE expires_at < ? LIMIT ?)`,
			)
			.run(ts, limit);
		return Number(res.changes);
	}
}
