import type { SkillHealthMetric, TelemetryStore } from "../contracts/app-capabilities.js";
import type { SimLog } from "./sim-log.js";

export interface SkillDojoOptions {
	/** Days of inactivity before a skill is auto-disabled as stale. Default: 30 */
	readonly staleSkillDays?: number;
	/** Maximum error rate (0..1) before a skill is auto-disabled as degraded. Default: 0.6 */
	readonly maxErrorRate?: number;
	/** Minimum invocations / run outcomes before error-rate disabling activates. Default: 5 */
	readonly minErrorSamples?: number;
	/** Optional SimLog for recording skill auto-disable and re-enable events. */
	readonly simLog?: SimLog;
}

export interface SkillDojoEvaluateOptions {
	/** Emit SimLog entries for newly disabled skills when `simLog` is configured. Default: true */
	readonly emitSimLog?: boolean;
}

export interface SkillDojoEvaluation {
	readonly evaluatedAt: number;
	readonly metrics: readonly SkillHealthMetric[];
	readonly newlyDisabled: readonly { readonly name: string; readonly reason: string }[];
	readonly allDisabled: readonly string[];
}

const MS_PER_DAY = 24 * 60 * 60 * 1000;

function positiveOr(value: number | undefined, fallback: number): number {
	return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback;
}

function clampRate(value: number | undefined, fallback: number): number {
	if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return fallback;
	return Math.min(1, value);
}

/**
 * Skill Dojo (Loop 1/2): tracks per-tool and per-skill health metrics and
 * automatically disables stale (> 30d unused) or severely degraded skills
 * (based on run-level outcome error rate as well as legacy invocation error rate).
 */
export class SkillDojo {
	private readonly telemetry: TelemetryStore;
	private readonly staleSkillDays: number;
	private readonly maxErrorRate: number;
	private readonly minErrorSamples: number;
	private readonly simLog?: SimLog;

	constructor(telemetry: TelemetryStore, options?: SkillDojoOptions) {
		this.telemetry = telemetry;
		// Guard against NaN / zero / negative thresholds, which would otherwise disable every skill
		// immediately (staleSkillDays <= 0) or never (NaN comparisons are always false).
		this.staleSkillDays = positiveOr(options?.staleSkillDays, 30);
		this.maxErrorRate = clampRate(options?.maxErrorRate, 0.6);
		this.minErrorSamples = Math.max(1, Math.floor(positiveOr(options?.minErrorSamples, 5)));
		this.simLog = options?.simLog;
	}

	async getHealthReport(tenantId: string, kind?: "tool" | "skill"): Promise<SkillHealthMetric[]> {
		return this.telemetry.getSkillMetrics(tenantId, kind);
	}

	async evaluateHealth(
		tenantId: string,
		nowMs: number = Date.now(),
		registeredSkills?: readonly { readonly name: string; readonly registeredAt?: number }[],
		evalOptions?: SkillDojoEvaluateOptions,
	): Promise<SkillDojoEvaluation> {
		const skillMetrics = await this.telemetry.getSkillMetrics(tenantId, "skill");
		const existingDisabled = new Set(await this.telemetry.listDisabledSkills(tenantId));
		const staleCutoffMs = nowMs - this.staleSkillDays * MS_PER_DAY;
		const newlyDisabled: Array<{ name: string; reason: string }> = [];
		const emitSimLog = evalOptions?.emitSimLog !== false;

		const seenSkills = new Set<string>();

		const disableSkill = async (name: string, reason: string, extraDelta?: Record<string, number>): Promise<void> => {
			await this.telemetry.setSkillDisabled(tenantId, name, true, reason, nowMs);
			existingDisabled.add(name);
			newlyDisabled.push({ name, reason });
			if (emitSimLog && this.simLog) {
				this.simLog.append({
					tenantId,
					targetModule: "skill-dojo",
					hypothesis: `skill-dojo:disable:${name}:${nowMs}`,
					patchSummary: `auto-disabled skill "${name}": ${reason}`,
					outcome: "reverted",
					evolveDelta: { disabledSkills: 1, ...extraDelta },
					heldOutDelta: {},
					regressionDetected: reason.startsWith("degraded"),
					notes: reason,
					createdAt: nowMs,
				});
			}
		};

		for (const metric of skillMetrics) {
			seenSkills.add(metric.name);
			if (existingDisabled.has(metric.name)) continue;

			if (metric.lastUsedAt < staleCutoffMs) {
				const ageDays = Math.floor((nowMs - metric.lastUsedAt) / MS_PER_DAY);
				const reason = `stale: unused for ${ageDays} days (threshold ${this.staleSkillDays}d)`;
				await disableSkill(metric.name, reason, { ageDays });
				continue;
			}

			// Prefer run-level outcome attribution when available; fall back to overall error rate for legacy rows.
			const hasRunStats = metric.runCalls !== undefined && metric.runCalls > 0;
			const sampleCount = hasRunStats ? metric.runCalls! : metric.calls;
			const effectiveRate = hasRunStats ? (metric.runErrorRate ?? 0) : metric.errorRate;
			if (sampleCount >= this.minErrorSamples && effectiveRate >= this.maxErrorRate) {
				const pct = Math.round(effectiveRate * 100);
				const label = hasRunStats ? "run outcomes" : "calls";
				const reason = `degraded: ${pct}% error rate across ${sampleCount} ${label}`;
				await disableSkill(metric.name, reason, { errorRate: effectiveRate, sampleCount });
			}
		}

		// Also check registered skills that have never been used since registration past staleSkillDays
		if (registeredSkills) {
			for (const skill of registeredSkills) {
				if (seenSkills.has(skill.name) || existingDisabled.has(skill.name)) continue;
				if (skill.registeredAt !== undefined && skill.registeredAt < staleCutoffMs) {
					const ageDays = Math.floor((nowMs - skill.registeredAt) / MS_PER_DAY);
					const reason = `stale: never used in ${ageDays} days since registration (threshold ${this.staleSkillDays}d)`;
					await disableSkill(skill.name, reason, { ageDays });
				}
			}
		}

		const updatedMetrics = await this.telemetry.getSkillMetrics(tenantId);
		return {
			evaluatedAt: nowMs,
			metrics: updatedMetrics,
			newlyDisabled,
			allDisabled: Array.from(existingDisabled).sort(),
		};
	}

	async reenableSkill(tenantId: string, skillName: string, options?: { readonly reason?: string; readonly nowMs?: number }): Promise<void> {
		const nowMs = options?.nowMs ?? Date.now();
		await this.telemetry.setSkillDisabled(tenantId, skillName, false, undefined, nowMs);
		if (this.simLog) {
			const reason = options?.reason ?? "operator re-enabled skill";
			this.simLog.append({
				tenantId,
				targetModule: "skill-dojo",
				hypothesis: `skill-dojo:reenable:${skillName}:${nowMs}`,
				patchSummary: `re-enabled skill "${skillName}": ${reason}`,
				outcome: "inconclusive",
				evolveDelta: { reenabledSkills: 1 },
				heldOutDelta: {},
				regressionDetected: false,
				notes: reason,
				createdAt: nowMs,
			});
		}
	}
}
