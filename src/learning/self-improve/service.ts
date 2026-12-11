import path from "node:path";
import { ForbiddenError } from "../../contracts/errors.js";
import { ADMIN_PERMISSIONS, hasPermission, type TenantContext } from "../../contracts/tenant-context.js";
import { isEvalCaseVisibleToTenant, loadEvalSet } from "../../evals/eval-set.js";
import type { EvalCase } from "../../evals/types.js";
import type { SimLog } from "../sim-log.js";
import { composePrompt, type ImprovementTarget } from "./candidate.js";
import {
	ImprovementError,
	type CanaryMonitorState,
	type ImprovementRecord,
	type ImprovementStore,
} from "./improvement-store.js";
import type { ImprovementLesson, LessonLedger } from "./lesson-ledger.js";
import {
	SELF_IMPROVE_TARGET,
	type ImprovementRunMode,
	type ImprovementRunReport,
	type SelfImprover,
} from "./self-improver.js";

export interface ImprovementServiceOptions {
	readonly store: ImprovementStore;
	readonly improver: SelfImprover;
	readonly simLog: SimLog;
	readonly lessonLedger?: LessonLedger;
	/** Root of the eval set: cases are read from `<evalsDir>/cases/*.json`. */
	readonly evalsDir: string;
	/** Static prompt without any learned addendum. */
	readonly basePrompt: string;
	/** Installs the effective prompt into the live harness (hot-replaces the core-prompt extension). */
	readonly applyPrompt: (effectivePrompt: string) => void;
	/** Optional callback to apply active `tool-guidance` overrides to live ToolPacks. */
	readonly applyToolGuidance?: (guidanceByTool: ReadonlyMap<string, string>) => void;
	/** Optional callback to apply active `verifier-rubric` criteria to the live answer verifier. */
	readonly applyVerifierRubric?: (rubrics: readonly string[]) => void;
	/** Optional callback to apply or remove an active `skill-draft` record. */
	readonly applySkillDrafts?: (records: readonly ImprovementRecord[]) => void;
}

export interface RunImprovementOptions {
	readonly mode?: ImprovementRunMode;
	readonly target?: ImprovementTarget;
	readonly extraCases?: readonly EvalCase[];
	readonly sequentialSteps?: number;
}

/**
 * Operator-facing surface of the self-improvement loop. Every method requires `admin:improvements`; the loop
 * itself can only create `pending_approval` records, and only `approve` (or policy-gated `autoActivateCanary`) goes live.
 */
export class ImprovementService {
	constructor(private readonly options: ImprovementServiceOptions) {}

	private require(tenant: TenantContext): void {
		if (!hasPermission(tenant, ADMIN_PERMISSIONS.improvements)) {
			throw new ForbiddenError(`Missing permission "${ADMIN_PERMISSIONS.improvements}"`);
		}
	}

	effectivePrompt(): string {
		// Process-global prompt: only tenantId === "*" (global) records may be pushed into it.
		return composePrompt(
			this.options.basePrompt,
			this.options.store.activeAddenda({ target: "core-prompt", tenantId: "*" }),
		);
	}

	/**
	 * Re-applies persisted active improvements to the live, process-global harness.
	 * Containment: ONLY records with tenantId === "*" are applied globally. Tenant-scoped
	 * active records are stored and approved, but deliberately NOT pushed into the shared
	 * registry callbacks here (they are applied per-run, e.g. by probe harnesses filtered
	 * to the run tenant); applying them globally would leak one tenant's guidance to all.
	 */
	apply(): void {
		this.options.applyPrompt(this.effectivePrompt());
		this.options.applyToolGuidance?.(this.options.store.activeToolGuidance("*"));
		this.options.applyVerifierRubric?.(this.options.store.activeVerifierRubrics("*"));
		this.options.applySkillDrafts?.(this.options.store.activeRecords({ target: "skill-draft", tenantId: "*" }));
	}

	/** Mutating transitions are refused while a run is probing: approving/rolling back mid-run would invalidate its measurement baseline. */
	private assertNotRunning(action: string): void {
		if (this.options.improver.isRunning()) {
			throw new ImprovementError(`Cannot ${action} while a self-improvement run is in progress`, "bad_state");
		}
	}

	async run(tenant: TenantContext, runOptions?: RunImprovementOptions): Promise<ImprovementRunReport> {
		this.require(tenant);
		// Tenant containment: a run for tenant X may only measure against its own cases
		// plus explicitly `shared` fixtures — never another tenant's private cases.
		// (Caller-supplied extraCases are trusted in-process inputs for this specific run.)
		const { cases } = loadEvalSet(path.join(this.options.evalsDir, "cases"));
		const visibleCases = cases.filter((c) => isEvalCaseVisibleToTenant(c, tenant.tenantId));
		const allCases = runOptions?.extraCases?.length ? [...visibleCases, ...runOptions.extraCases] : visibleCases;
		return this.options.improver.run({
			requestedBy: `${tenant.tenantId}/${tenant.userId}`,
			tenantId: tenant.tenantId,
			cases: allCases,
			...(runOptions?.mode ? { mode: runOptions.mode } : {}),
			...(runOptions?.target ? { target: runOptions.target } : {}),
			...(runOptions?.sequentialSteps !== undefined ? { sequentialSteps: runOptions.sequentialSteps } : {}),
		});
	}

	/** Internal run entry point for the trusted autonomous scheduler (bypasses HTTP tenant RBAC). */
	async runAutonomous(input: {
		readonly tenantId: string;
		readonly cases: readonly EvalCase[];
		readonly mode?: ImprovementRunMode;
		readonly target?: ImprovementTarget;
	}): Promise<ImprovementRunReport> {
		return this.options.improver.run({
			requestedBy: `scheduler:${input.tenantId}`,
			tenantId: input.tenantId,
			cases: input.cases,
			...(input.mode ? { mode: input.mode } : {}),
			...(input.target ? { target: input.target } : {}),
		});
	}

	isRunning(): boolean {
		return this.options.improver.isRunning();
	}

	list(tenant: TenantContext): { records: ImprovementRecord[]; activeIds: string[] } {
		this.require(tenant);
		return { records: this.options.store.list(), activeIds: this.options.store.activeIds() };
	}

	listPendingCount(): number {
		return this.options.store.list({ status: "pending_approval" }).length;
	}

	listActiveCanaries(tenantId?: string): ImprovementRecord[] {
		return this.options.store
			.activeRecords(tenantId ? { tenantId } : undefined)
			.filter((rec) => rec.canary !== undefined);
	}

	listLessons(tenant: TenantContext, filter?: { readonly target?: ImprovementTarget; readonly limit?: number }): ImprovementLesson[] {
		this.require(tenant);
		if (!this.options.lessonLedger) return [];
		return this.options.lessonLedger.list({
			tenantId: tenant.tenantId,
			...(filter?.target ? { target: filter.target } : {}),
			...(filter?.limit !== undefined ? { limit: filter.limit } : {}),
		});
	}

	get(tenant: TenantContext, id: string): ImprovementRecord {
		this.require(tenant);
		const record = this.options.store.get(id);
		if (!record) throw new ImprovementError(`Improvement "${id}" not found`, "not_found");
		return record;
	}

	approve(tenant: TenantContext, id: string, note?: string): ImprovementRecord {
		this.require(tenant);
		this.assertNotRunning("approve an improvement");
		const record = this.options.store.approve(id, `${tenant.tenantId}/${tenant.userId}`, note);
		this.apply();
		return record;
	}

	/**
	 * Low-risk autonomous activation (used strictly by `ImprovementScheduler` in `low_risk_auto` mode).
	 * Only permits `skill-draft` or `tool-guidance` records with canary monitoring attached.
	 */
	autoActivateCanary(id: string, actor: string, canary: CanaryMonitorState, note?: string): ImprovementRecord {
		this.assertNotRunning("auto-activate a canary improvement");
		const existing = this.options.store.get(id);
		if (!existing) throw new ImprovementError(`Improvement "${id}" not found`, "not_found");
		const target = existing.target ?? "core-prompt";
		if (target !== "skill-draft" && target !== "tool-guidance") {
			throw new ImprovementError(
				`Refusing autonomous activation of target "${target}"; only low-risk "skill-draft" and "tool-guidance" may auto-activate.`,
				"bad_state",
			);
		}
		const record = this.options.store.approve(id, actor, note ?? "auto-promoted under low_risk_auto canary policy", canary);
		this.apply();
		return record;
	}

	reject(tenant: TenantContext, id: string, note?: string): ImprovementRecord {
		this.require(tenant);
		return this.options.store.reject(id, `${tenant.tenantId}/${tenant.userId}`, note);
	}

	rollback(tenant: TenantContext, id: string, note?: string): ImprovementRecord {
		this.require(tenant);
		return this.rollbackInternal(tenant.tenantId, `${tenant.tenantId}/${tenant.userId}`, id, note);
	}

	/** Trusted internal rollback used by canary monitoring when live friction spikes. */
	rollbackCanary(tenantId: string, id: string, reason: string): ImprovementRecord {
		return this.rollbackInternal(tenantId, `canary-monitor:${tenantId}`, id, reason);
	}

	private rollbackInternal(tenantId: string, actor: string, id: string, note?: string): ImprovementRecord {
		// Covers both rollback() and rollbackCanary().
		this.assertNotRunning("roll back an improvement");
		const record = this.options.store.rollback(id, actor, note);
		this.apply();
		const target = record.target ?? SELF_IMPROVE_TARGET;
		// A rolled-back idea must not be proposed again: record it next to its original "win".
		const simEntry = this.options.simLog.append({
			tenantId,
			targetModule: target,
			hypothesis: record.hypothesis,
			patchSummary: `rolled back ${target} improvement ${record.id}`,
			outcome: "reverted",
			evolveDelta: {},
			heldOutDelta: {},
			regressionDetected: true,
			notes: note ?? "rolled back",
		});
		this.options.lessonLedger?.recordOutcome({
			tenantId,
			target,
			// Persisted at propose time so the reversion lands on the original winning row
			// for the same failure pattern (the hypothesis text would create a new row).
			failurePattern: record.lessonFailurePattern ?? record.hypothesis,
			lesson: `Reverted: ${record.hypothesis} (${note ?? "regression detected"})`,
			outcome: "reverted",
			simId: simEntry.id,
		});
		return record;
	}
}
