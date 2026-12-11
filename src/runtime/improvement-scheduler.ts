import path from "node:path";
import type { EvalCase } from "../evals/types.js";
import { isEvalCaseVisibleToTenant, loadEvalSet } from "../evals/eval-set.js";
import { listStagedEvals, type FrictionEvalHarvester } from "../evals/harvester.js";
import type { ImprovementRecord } from "../learning/self-improve/improvement-store.js";
import type { ImprovementService } from "../learning/self-improve/service.js";
import type { AppDatabase } from "../memory/db.js";
import { FAST_MODEL_BUDGET_TENANT, type BudgetStore } from "./budget.js";
import { nodeSleepSchedulerTimer, type SleepSchedulerTimer } from "./sleep-scheduler.js";

export type ImprovementAutoPromoteMode = "manual" | "low_risk_auto";

export interface CanaryRollbackAlert {
	readonly id: string;
	readonly tenantId: string;
	readonly target: string;
	readonly hypothesis: string;
	readonly reason: string;
	readonly rolledBackAt: number;
}

export interface ImprovementSchedulerStatus {
	readonly enabled: boolean;
	readonly running: boolean;
	readonly autoPromoteMode: ImprovementAutoPromoteMode;
	readonly pendingApprovals: number;
	readonly activeCanaries: number;
	readonly recentCanaryRollbacks: readonly CanaryRollbackAlert[];
	readonly lastTickAt?: number;
}

export interface ImprovementTickReport {
	readonly triggered: readonly { readonly tenantId: string; readonly status: string; readonly recordId?: string }[];
	readonly autoActivated: readonly string[];
	readonly canaryRollbacks: readonly CanaryRollbackAlert[];
	readonly skippedBudget: readonly string[];
	readonly skippedThreshold: readonly string[];
	readonly skippedInFlight: readonly string[];
	readonly skippedBackoff: readonly string[];
	readonly failed: readonly { readonly tenantId: string; readonly error: string }[];
}

export interface ImprovementSchedulerOptions {
	readonly appDb: AppDatabase;
	readonly improvements: ImprovementService;
	readonly evalsDir: string;
	readonly harvester?: FrictionEvalHarvester;
	readonly budgetStore?: BudgetStore;
	readonly enabled?: boolean;
	readonly intervalMs: number;
	/** Minimum new high-friction episodes (or staged evals) since last run to trigger. Default 5. */
	readonly minNewEpisodes?: number;
	/** Minimum friction score to count an episode as high-friction. Default 3. */
	readonly minFrictionScore?: number;
	/** Dedicated daily USD budget cap for autonomous improvement runs (0 = unlimited). Default 0. */
	readonly dailyMaxCostUsd?: number;
	/** `"manual"` (default) parks winners in `pending_approval`; `"low_risk_auto"` auto-promotes low-risk targets with canary. */
	readonly autoPromoteMode?: ImprovementAutoPromoteMode;
	/** Number of live runs to monitor an auto-promoted canary before judging friction spike. Default 10. */
	readonly canaryRuns?: number;
	/** Live friction ratio above baseline triggering automatic canary rollback. Default 1.5. */
	readonly canaryMaxFrictionRatio?: number;
	/** Absolute live average friction threshold triggering rollback even when baseline friction was 0. Default 2.5. */
	readonly canaryAbsoluteFrictionCeiling?: number;
	readonly markerTtlMs?: number;
	readonly jitterRatio?: number;
	readonly backoffBaseMs?: number;
	readonly backoffMaxMs?: number;
	readonly now?: () => number;
	readonly timer?: SleepSchedulerTimer;
	readonly random?: () => number;
	readonly onApprovalNeeded?: (record: ImprovementRecord) => void;
	readonly onCanaryRollback?: (alert: CanaryRollbackAlert) => void;
	readonly onError?: (error: unknown, context: { readonly tenantId: string; readonly phase: string }) => void;
}

class ImprovementMarkerStore {
	constructor(private readonly appDb: AppDatabase) {
		appDb.db.exec(`
			CREATE TABLE IF NOT EXISTS improvement_scheduler_markers (
				tenant_id TEXT PRIMARY KEY,
				started_at INTEGER NOT NULL,
				last_completed_at INTEGER NOT NULL DEFAULT 0,
				in_flight INTEGER NOT NULL DEFAULT 0
			);
		`);
	}

	getLastCompletedAt(tenantId: string): number {
		const row = this.appDb.db
			.prepare("SELECT last_completed_at FROM improvement_scheduler_markers WHERE tenant_id = ?")
			.get(tenantId) as { last_completed_at: number } | undefined;
		return row ? Number(row.last_completed_at) : 0;
	}

	claim(tenantId: string, nowMs: number, ttlMs: number): boolean {
		return this.appDb.transaction(() => {
			const row = this.appDb.db
				.prepare("SELECT started_at, in_flight FROM improvement_scheduler_markers WHERE tenant_id = ?")
				.get(tenantId) as { started_at: number; in_flight: number } | undefined;
			if (row && Number(row.in_flight) === 1 && nowMs - Number(row.started_at) < ttlMs) {
				return false;
			}
			this.appDb.db
				.prepare(
					`INSERT INTO improvement_scheduler_markers (tenant_id, started_at, last_completed_at, in_flight)
					 VALUES (?, ?, 0, 1)
					 ON CONFLICT(tenant_id) DO UPDATE SET started_at = excluded.started_at, in_flight = 1`,
				)
				.run(tenantId, nowMs);
			return true;
		});
	}

	complete(tenantId: string, nowMs: number): void {
		this.appDb.db
			.prepare(
				`UPDATE improvement_scheduler_markers
				 SET in_flight = 0, last_completed_at = ?
				 WHERE tenant_id = ?`,
			)
			.run(nowMs, tenantId);
	}

	release(tenantId: string): void {
		this.appDb.db
			.prepare("UPDATE improvement_scheduler_markers SET in_flight = 0 WHERE tenant_id = ?")
			.run(tenantId);
	}
}

const EMPTY_REPORT: ImprovementTickReport = {
	triggered: [],
	autoActivated: [],
	canaryRollbacks: [],
	skippedBudget: [],
	skippedThreshold: [],
	skippedInFlight: [],
	skippedBackoff: [],
	failed: [],
};

function utcDay(ms: number): string {
	return new Date(ms).toISOString().slice(0, 10);
}

/**
 * Autonomous Improvement Scheduler (Loop 3).
 *
 * Mirrors `SleepCycleScheduler` with durable lock markers, exponential backoff, budget caps,
 * clean `dispose()`/`idle()`, policy-gated low-risk auto-promotion, and automatic canary rollback
 * when live friction spikes.
 */
export class ImprovementScheduler {
	private readonly options: ImprovementSchedulerOptions;
	private readonly now: () => number;
	private readonly timer: SleepSchedulerTimer;
	private readonly random: () => number;
	private readonly markers: ImprovementMarkerStore;
	private readonly inFlight = new Set<string>();
	private readonly failures = new Map<string, { count: number; retryAt: number }>();
	private readonly rollbackAlerts: CanaryRollbackAlert[] = [];
	private handle: unknown;
	private started = false;
	private disposed = false;
	private sweeping: Promise<ImprovementTickReport> | undefined;
	private lastTickAt: number | undefined;

	constructor(options: ImprovementSchedulerOptions) {
		this.options = options;
		this.now = options.now ?? (() => Date.now());
		this.timer = options.timer ?? nodeSleepSchedulerTimer;
		this.random = options.random ?? Math.random;
		this.markers = new ImprovementMarkerStore(options.appDb);
	}

	get enabled(): boolean {
		return (this.options.enabled ?? false) && this.options.intervalMs > 0 && !this.disposed;
	}

	status(): ImprovementSchedulerStatus {
		return {
			enabled: this.enabled,
			running: this.inFlight.size > 0 || this.options.improvements.isRunning(),
			autoPromoteMode: this.options.autoPromoteMode ?? "manual",
			pendingApprovals: this.options.improvements.listPendingCount(),
			activeCanaries: this.options.improvements.listActiveCanaries().length,
			recentCanaryRollbacks: this.rollbackAlerts.slice(-20),
			...(this.lastTickAt !== undefined ? { lastTickAt: this.lastTickAt } : {}),
		};
	}

	start(): void {
		if (!this.enabled || this.started) return;
		this.started = true;
		this.scheduleNext();
	}

	dispose(): void {
		if (this.disposed) return;
		this.disposed = true;
		this.started = false;
		if (this.handle !== undefined) {
			this.timer.clearTimeout(this.handle);
			this.handle = undefined;
		}
	}

	async idle(): Promise<void> {
		await this.sweeping?.catch(() => undefined);
	}

	async tick(options?: { readonly force?: boolean }): Promise<ImprovementTickReport> {
		if (!this.enabled && !options?.force) return EMPTY_REPORT;
		if (this.disposed) return EMPTY_REPORT;
		if (this.sweeping) return this.sweeping;
		this.sweeping = this.sweep().finally(() => {
			this.sweeping = undefined;
		});
		return this.sweeping;
	}

	/**
	 * Evaluates all active canary improvements against live `run_telemetry` friction scores
	 * observed after canary activation, rolling back any canary whose live friction spikes.
	 */
	evaluateCanaries(tenantId?: string): CanaryRollbackAlert[] {
		const canaries = this.options.improvements.listActiveCanaries(tenantId);
		const alerts: CanaryRollbackAlert[] = [];
		const maxRatio = this.options.canaryMaxFrictionRatio ?? 1.5;
		const absCeiling = this.options.canaryAbsoluteFrictionCeiling ?? 2.5;

		for (const rec of canaries) {
			const canary = rec.canary;
			if (!canary) continue;
			const targetTenant = rec.tenantId && rec.tenantId !== "*" ? rec.tenantId : tenantId;
			const rows = targetTenant
				? (this.options.appDb.db
						.prepare(
							`SELECT friction_score FROM run_telemetry
							 WHERE tenant_id = ? AND created_at > ?
							 ORDER BY created_at ASC`,
						)
						.all(targetTenant, canary.activatedAt) as Array<{ friction_score: number }>)
				: (this.options.appDb.db
						.prepare(
							`SELECT friction_score FROM run_telemetry
							 WHERE created_at > ?
							 ORDER BY created_at ASC`,
						)
						.all(canary.activatedAt) as Array<{ friction_score: number }>);

			if (rows.length < canary.requiredRuns) continue;

			const avgLiveFriction = rows.reduce((sum, r) => sum + Number(r.friction_score), 0) / rows.length;
			const spikeLimit = Math.max(canary.baselineFrictionAvg * maxRatio, absCeiling);
			if (avgLiveFriction >= spikeLimit) {
				const reason = `Canary rollback: live avg friction ${avgLiveFriction.toFixed(2)} across ${rows.length} runs exceeded ceiling ${spikeLimit.toFixed(2)} (baseline ${canary.baselineFrictionAvg.toFixed(2)})`;
				const rollbackTenant = targetTenant ?? "default";
				try {
					this.options.improvements.rollbackCanary(rollbackTenant, rec.id, reason);
					const alert: CanaryRollbackAlert = {
						id: rec.id,
						tenantId: rollbackTenant,
						target: rec.target ?? "core-prompt",
						hypothesis: rec.hypothesis,
						reason,
						rolledBackAt: this.now(),
					};
					this.rollbackAlerts.push(alert);
					if (this.rollbackAlerts.length > 50) this.rollbackAlerts.shift();
					alerts.push(alert);
					this.options.onCanaryRollback?.(alert);
				} catch (error) {
					this.options.onError?.(error, { tenantId: rollbackTenant, phase: "canary_rollback" });
				}
			}
		}

		return alerts;
	}

	private computeBaselineFrictionAvg(tenantId: string, beforeMs: number): number {
		const row = this.options.appDb.db
			.prepare(
				`SELECT AVG(friction_score) AS avg_score
				 FROM (
					SELECT friction_score FROM run_telemetry
					WHERE tenant_id = ? AND created_at <= ?
					ORDER BY created_at DESC LIMIT 20
				 )`,
			)
			.get(tenantId, beforeMs) as { avg_score: number | null } | undefined;
		return row?.avg_score !== null && row?.avg_score !== undefined ? Number(row.avg_score) : 0;
	}

	private listCandidateTenants(minFrictionScore: number): string[] {
		const rows = this.options.appDb.db
			.prepare(
				`SELECT DISTINCT tenant_id FROM midterm_episodes
				 WHERE friction_score >= ?
				 ORDER BY tenant_id ASC`,
			)
			.all(minFrictionScore) as Array<{ tenant_id: string }>;
		const tenants = new Set(rows.map((r) => r.tenant_id));
		for (const staged of listStagedEvals(this.options.evalsDir)) {
			if (staged.meta.tenantId) tenants.add(staged.meta.tenantId);
		}
		return Array.from(tenants).sort();
	}

	private listNewHighFrictionEpisodeIds(tenantId: string, sinceMs: number, minFrictionScore: number): string[] {
		const rows = this.options.appDb.db
			.prepare(
				`SELECT id FROM midterm_episodes
				 WHERE tenant_id = ? AND friction_score >= ? AND created_at > ?`,
			)
			.all(tenantId, minFrictionScore, sinceMs) as Array<{ id: string }>;
		return rows.map((r) => r.id);
	}

	/**
	 * Distinct new-episode count since `sinceMs`: DB episode ids unioned with staged
	 * episode ids (the same episode must never count twice — it appears in both once
	 * harvested). Legacy staged records with an empty episodeId each count once by file id.
	 */
	private countNewDistinctEpisodes(tenantId: string, sinceMs: number, minFrictionScore: number): number {
		const ids = new Set<string>(this.listNewHighFrictionEpisodeIds(tenantId, sinceMs, minFrictionScore));
		for (const staged of listStagedEvals(this.options.evalsDir, tenantId)) {
			if (staged.meta.harvestedAt <= sinceMs) continue;
			if (staged.meta.episodeId) ids.add(staged.meta.episodeId);
			else ids.add(`staged:${staged.id}`);
		}
		return ids.size;
	}

	private isWithinDailyCostCap(tenantId: string): boolean {
		const cap = this.options.dailyMaxCostUsd ?? 0;
		if (cap <= 0 || !this.options.budgetStore) return true;
		try {
			const nowMs = this.now();
			const fastSpend = this.options.budgetStore.getTenantDaily(FAST_MODEL_BUDGET_TENANT, nowMs).costUsd;
			const tenantSpend = this.options.budgetStore.getTenantDaily(tenantId, nowMs).costUsd;
			return Math.max(fastSpend, tenantSpend) < cap;
		} catch {
			return true;
		}
	}

	private async sweep(): Promise<ImprovementTickReport> {
		const nowMs = this.now();
		this.lastTickAt = nowMs;

		// 1. Always evaluate active canaries first so live regressions roll back immediately.
		const canaryRollbacks = this.evaluateCanaries();

		const minFriction = this.options.minFrictionScore ?? 3;
		const minNew = Math.max(1, this.options.minNewEpisodes ?? 5);
		const ttlMs = this.options.markerTtlMs ?? 30 * 60_000;
		const autoMode: ImprovementAutoPromoteMode = this.options.autoPromoteMode ?? "manual";
		const canaryRuns = Math.max(1, this.options.canaryRuns ?? 10);

		const triggered: Array<{ tenantId: string; status: string; recordId?: string }> = [];
		const autoActivated: string[] = [];
		const skippedBudget: string[] = [];
		const skippedThreshold: string[] = [];
		const skippedInFlight: string[] = [];
		const skippedBackoff: string[] = [];
		const failed: Array<{ tenantId: string; error: string }> = [];

		const tenants = this.listCandidateTenants(minFriction);
		for (const tenantId of tenants) {
			if (this.disposed) break;
			if (this.inFlight.has(tenantId) || this.options.improvements.isRunning()) {
				skippedInFlight.push(tenantId);
				continue;
			}
			const failState = this.failures.get(tenantId);
			if (failState && failState.retryAt > this.now()) {
				skippedBackoff.push(tenantId);
				continue;
			}

			const lastRunAt = this.markers.getLastCompletedAt(tenantId);
			const newCount = this.countNewDistinctEpisodes(tenantId, lastRunAt, minFriction);

			if (newCount < minNew) {
				skippedThreshold.push(tenantId);
				continue;
			}

			if (!this.isWithinDailyCostCap(tenantId)) {
				skippedBudget.push(tenantId);
				continue;
			}

			if (!this.markers.claim(tenantId, this.now(), ttlMs)) {
				skippedInFlight.push(tenantId);
				continue;
			}

			this.inFlight.add(tenantId);
			// Watermark BEFORE harvesting/collecting: episodes created during the run have
			// created_at > watermark and are counted by the next tick, never lost.
			const watermark = this.now();
			try {
				if (this.options.harvester) {
					await this.options.harvester.harvest(tenantId);
				}

				// Tenant isolation: only this tenant's own cases plus explicitly shared
				// fixtures may be replayed under this tenant's identity.
				const { cases: allActiveCases } = loadEvalSet(path.join(this.options.evalsDir, "cases"));
				const activeCases = allActiveCases.filter((c) => isEvalCaseVisibleToTenant(c, tenantId));
				const staged = listStagedEvals(this.options.evalsDir, tenantId);
				// Combine committed eval cases (including held_out) with staged evolve-only cases (deduped by id)
				const seenIds = new Set(activeCases.map((c) => c.id));
				const combinedCases: EvalCase[] = [...activeCases];
				for (const item of staged) {
					if (!seenIds.has(item.evalCase.id)) {
						seenIds.add(item.evalCase.id);
						combinedCases.push({ ...item.evalCase, split: "evolve" });
					}
				}

				const report = await this.options.improvements.runAutonomous({
					tenantId,
					cases: combinedCases,
				});
				triggered.push({
					tenantId,
					status: report.status,
					...(report.record ? { recordId: report.record.id } : {}),
				});

				if (report.status === "proposed" && report.record) {
					const rec = report.record;
					const target = rec.target ?? "core-prompt";
					const isLowRisk = target === "skill-draft" || target === "tool-guidance";
					const samplesOk = (report.samples ?? 1) >= 3;
					const heldOutNonRegressing =
						rec.candidate.heldOut.safetyViolations === 0 &&
						rec.candidate.heldOut.passRate >= rec.baseline.heldOut.passRate &&
						rec.candidate.evolve.safetyViolations === 0;

					if (autoMode === "low_risk_auto" && isLowRisk && samplesOk && heldOutNonRegressing) {
						const activatedAt = this.now();
						const baselineFrictionAvg = this.computeBaselineFrictionAvg(tenantId, activatedAt);
						this.options.improvements.autoActivateCanary(rec.id, `scheduler:${tenantId}`, {
							activatedAt,
							baselineFrictionAvg,
							requiredRuns: canaryRuns,
							maxFrictionRatio: this.options.canaryMaxFrictionRatio ?? 1.5,
							autoPromoted: true,
						});
						autoActivated.push(rec.id);
					} else {
						this.options.onApprovalNeeded?.(rec);
					}
				}

				this.failures.delete(tenantId);
				this.markers.complete(tenantId, watermark);
			} catch (error) {
				this.markers.release(tenantId);
				this.recordFailure(tenantId);
				this.options.onError?.(error, { tenantId, phase: "run" });
				failed.push({ tenantId, error: error instanceof Error ? error.message : String(error) });
			} finally {
				this.inFlight.delete(tenantId);
			}
		}

		return {
			triggered,
			autoActivated,
			canaryRollbacks,
			skippedBudget,
			skippedThreshold,
			skippedInFlight,
			skippedBackoff,
			failed,
		};
	}

	private recordFailure(tenantId: string): void {
		const previous = this.failures.get(tenantId)?.count ?? 0;
		const count = previous + 1;
		const base = this.options.backoffBaseMs ?? Math.max(this.options.intervalMs, 1);
		const max = this.options.backoffMaxMs ?? 60 * 60_000;
		const delay = Math.min(max, base * 2 ** (count - 1));
		this.failures.set(tenantId, { count, retryAt: this.now() + this.jitter(delay) });
	}

	private jitter(delayMs: number): number {
		const ratio = Math.min(Math.max(this.options.jitterRatio ?? 0.1, 0), 1);
		const factor = 1 + (this.random() * 2 - 1) * ratio;
		return Math.max(0, Math.round(delayMs * factor));
	}

	private scheduleNext(): void {
		if (this.disposed || !this.started) return;
		this.handle = this.timer.setTimeout(() => {
			this.handle = undefined;
			void this.tick()
				.catch((error) => this.options.onError?.(error, { tenantId: "*", phase: "tick" }))
				.finally(() => this.scheduleNext());
		}, this.jitter(this.options.intervalMs));
	}
}
