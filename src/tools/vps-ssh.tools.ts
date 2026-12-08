import { execFile } from "node:child_process";
import type { ToolExecutionResult } from "@earendil-works/pi-durable";
import { int, obj, oneOf, opt, str } from "@earendil-works/pi-schema";
import type { ToolPackDefinition } from "../harness/registry.js";
import { createTenantScopedTool, defineToolPack } from "./tool-pack.js";

/**
 * Hardened VPS SSH inspection & bounded execution ToolPack.
 *
 * - `vps_inspect`: read-only structured allowlist (`replay: "safe"`), zero raw shell interpolation.
 * - `vps_exec`: bounded remote command execution (`replay: "unsafe"`, `callers: ["model"]`)
 *   protected by deterministic catastrophic-command blocking (`validateSafeExecCommand`).
 * - Credentials (`privateKeyPath`, SSH config) remain inside the host executor and are never
 *   returned to the model.
 */

export interface SshExecResult {
	readonly stdout: string;
	readonly stderr: string;
	readonly exitCode: number;
	readonly truncated?: boolean;
}

export interface SshExecOptions {
	readonly timeoutMs: number;
	readonly maxBufferBytes: number;
	readonly signal?: AbortSignal;
}

export type SshExecutor = (command: string, options: SshExecOptions) => Promise<SshExecResult>;

export interface VpsSshToolPackOptions {
	/** Target VPS hostname or IP address (must not start with `-`). */
	readonly host: string;
	/** Optional SSH username (e.g. `"root"` or `"deploy"`). */
	readonly user?: string;
	/** Optional SSH port (1-65535). */
	readonly port?: number;
	/** Path to SSH private key file (`-i`). Never logged or exposed to the model. */
	readonly privateKeyPath?: string;
	/** Optional `UserKnownHostsFile` path. */
	readonly knownHostsPath?: string;
	/** OpenSSH `StrictHostKeyChecking` mode (default `"accept-new"`). */
	readonly strictHostKeyChecking?: "yes" | "accept-new" | "no";
	/** SSH TCP connection timeout in seconds (default 10). */
	readonly connectTimeoutSec?: number;
	/** Default per-command timeout in milliseconds (default 30_000). */
	readonly commandTimeoutMs?: number;
	/** Maximum combined stdout/stderr bytes captured per command (default 512KB). */
	readonly maxBufferBytes?: number;
	/** Override SSH binary path (default `"ssh"`). */
	readonly sshBinary?: string;
	/** Optional custom executor (used in tests or custom SSH transports). */
	readonly executor?: SshExecutor;
}

export const VPS_READ_ONLY_TOOLS = ["vps_inspect"] as const;

export const VPS_TOOL_PERMISSIONS: Readonly<Record<string, string>> = {
	vps_inspect: "devops:read",
	vps_exec: "devops:write",
};

const DEFAULT_CONNECT_TIMEOUT_SEC = 10;
const DEFAULT_COMMAND_TIMEOUT_MS = 30_000;
const DEFAULT_MAX_BUFFER_BYTES = 512 * 1024;
const MAX_EXEC_COMMAND_CHARS = 4096;

const SAFE_HOST_PATTERN = /^[a-zA-Z0-9][a-zA-Z0-9.:-]{0,252}$/;
const SAFE_USER_PATTERN = /^[a-zA-Z0-9_][a-zA-Z0-9._-]{0,63}$/;
const SAFE_CONTAINER_NAME = /^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$/;
const SAFE_SERVICE_NAME = /^[a-zA-Z0-9][a-zA-Z0-9_.@-]{0,127}$/;

export interface CommandSafetyResult {
	readonly ok: boolean;
	readonly reason?: string;
}

const CATASTROPHIC_COMMAND_RULES: readonly { readonly pattern: RegExp; readonly reason: string }[] = [
	{
		pattern: /\brm\b[^;&|\n]*--no-preserve-root/i,
		reason: "rm --no-preserve-root is forbidden.",
	},
	{
		pattern: /\brm\b[^;&|\n]*(?:-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r|--recursive\s+--force|--force\s+--recursive)[^;&|\n]*\s+(?:\/(?:\s|$|\*|;|&&|\|\|)|~(?:\/|\s|$)|\/(?:etc|var|usr|bin|sbin|lib|lib64|boot|root|home|proc|sys|dev)(?:\/?\*?)?(?:\s|$|;|&&|\|\|))/i,
		reason: "Recursive forced deletion targeting root or critical system directories is forbidden.",
	},
	{
		pattern: /\brm\b(?=[^;&|\n]*\s(?:-[a-zA-Z]*[rR][a-zA-Z]*|--recursive)\b)(?=[^;&|\n]*\s(?:-[a-zA-Z]*f[a-zA-Z]*|--force)\b)[^;&|\n]*\s+(?:\/(?:\s|$|\*|;|&&|\|\|)|~(?:\/|\s|$)|\/(?:etc|var|usr|bin|sbin|lib|lib64|boot|root|home|proc|sys|dev)(?:\/?\*?)?(?:\s|$|;|&&|\|\|))/i,
		reason: "Recursive forced deletion targeting root or critical system directories is forbidden.",
	},
	{
		pattern: /\b(?:mkfs(?:\.[a-z0-9_+-]+)?|mke2fs|wipefs|fdisk|parted|shred)\b/i,
		reason: "Disk formatting or destructive block-device utilities are forbidden.",
	},
	{
		pattern: /\bdd\b[^;&|\n]*\bif=/i,
		reason: "Raw disk copy via `dd if=` is forbidden.",
	},
	{
		pattern: /:\s*\(\s*\)\s*\{[^}]*:\s*\|\s*:[^}]*&[^}]*\}|\(\s*\)\s*\{[^}]*\|[^}]*&[^}]*\}/,
		reason: "Fork bomb patterns are forbidden.",
	},
	{
		pattern: /\bchmod\b[^;&|\n]*(?:-R|--recursive)[^;&|\n]*\b(?:0?777|0?000)\b[^;&|\n]*\s+\/(?:\*|\s|$|;|&&|\|\|)/i,
		reason: "Recursive root permission reset (`chmod -R 777 /`) is forbidden.",
	},
	{
		pattern: /(?:>>?|\b(?:tee|cp|mv|rm|truncate|dd|install|sed\s+-i|perl\s+-pi)\b)[^;&|\n]*(?:\/etc\/(?:shadow|gshadow|passwd|sudoers)|authorized_keys)\b/i,
		reason: "Modifying `/etc/shadow`, `/etc/passwd`, `/etc/sudoers`, or `authorized_keys` is forbidden.",
	},
	{
		pattern: /(?:\/etc\/(?:shadow|gshadow|passwd|sudoers)|authorized_keys)[^;&|\n]*(?:>>?|\btee\b)/i,
		reason: "Modifying `/etc/shadow`, `/etc/passwd`, `/etc/sudoers`, or `authorized_keys` is forbidden.",
	},
	{
		pattern: />\s*\/dev\/(?:sd|nvme|vd|hd|xvd)[a-z0-9]*/i,
		reason: "Writing directly to block devices is forbidden.",
	},
	{
		pattern: /\b(?:shutdown|reboot|poweroff|halt|telinit\s+[06]|init\s+[06]|systemctl\s+(?:poweroff|reboot|halt))\b/i,
		reason: "Host power-state commands (`shutdown`, `reboot`, `poweroff`, `init 0`) are forbidden.",
	},
];

/**
 * Deterministically validates a shell command before `vps_exec` runs it on the VPS.
 * Hard-blocks catastrophic and credential-tampering patterns.
 */
export function validateSafeExecCommand(command: string): CommandSafetyResult {
	const trimmed = command.trim();
	if (trimmed.length === 0) {
		return { ok: false, reason: "Command must not be empty." };
	}
	if (trimmed.includes("\0")) {
		return { ok: false, reason: "Command must not contain null bytes." };
	}
	if (trimmed.length > MAX_EXEC_COMMAND_CHARS) {
		return { ok: false, reason: `Command exceeds maximum length of ${MAX_EXEC_COMMAND_CHARS} characters.` };
	}
	for (const rule of CATASTROPHIC_COMMAND_RULES) {
		if (rule.pattern.test(trimmed)) {
			return { ok: false, reason: rule.reason };
		}
	}
	return { ok: true };
}

function createDefaultSshExecutor(options: VpsSshToolPackOptions): SshExecutor {
	const host = options.host.trim();
	if (!SAFE_HOST_PATTERN.test(host)) {
		throw new Error(`Invalid VPS SSH host "${options.host}".`);
	}
	const user = options.user?.trim();
	if (user !== undefined && user.length > 0 && !SAFE_USER_PATTERN.test(user)) {
		throw new Error(`Invalid VPS SSH user "${options.user}".`);
	}
	if (options.port !== undefined && (!Number.isInteger(options.port) || options.port < 1 || options.port > 65535)) {
		throw new Error(`Invalid VPS SSH port "${options.port}".`);
	}

	const sshBinary = options.sshBinary ?? "ssh";
	const connectTimeoutSec = Math.max(1, Math.min(60, Math.floor(options.connectTimeoutSec ?? DEFAULT_CONNECT_TIMEOUT_SEC)));
	const strictHostKeyChecking = options.strictHostKeyChecking ?? "accept-new";
	const destination = user ? `${user}@${host}` : host;

	const baseArgs: string[] = [
		"-o",
		"BatchMode=yes",
		"-o",
		`ConnectTimeout=${connectTimeoutSec}`,
		"-o",
		`StrictHostKeyChecking=${strictHostKeyChecking}`,
	];
	if (options.knownHostsPath) {
		baseArgs.push("-o", `UserKnownHostsFile=${options.knownHostsPath}`);
	}
	if (options.privateKeyPath) {
		baseArgs.push("-i", options.privateKeyPath);
	}
	if (options.port !== undefined) {
		baseArgs.push("-p", String(options.port));
	}
	baseArgs.push("--", destination);

	return (command, execOptions) =>
		new Promise<SshExecResult>((resolve, reject) => {
			if (execOptions.signal?.aborted) {
				reject(execOptions.signal.reason instanceof Error ? execOptions.signal.reason : new Error("SSH command aborted"));
				return;
			}
			execFile(
				sshBinary,
				[...baseArgs, command],
				{
					timeout: execOptions.timeoutMs,
					maxBuffer: execOptions.maxBufferBytes,
					signal: execOptions.signal,
					encoding: "utf8",
					windowsHide: true,
				},
				(error, stdout, stderr) => {
					const outStr = typeof stdout === "string" ? stdout : "";
					const errStr = typeof stderr === "string" ? stderr : "";
					if (!error) {
						resolve({ stdout: outStr, stderr: errStr, exitCode: 0 });
						return;
					}
					const errObj = error as NodeJS.ErrnoException & { code?: number | string; killed?: boolean; signal?: string };
					if (errObj.code === "ERR_CHILD_PROCESS_STDIO_MAXBUFFER") {
						resolve({
							stdout: outStr,
							stderr: errStr || `SSH output exceeded maxBuffer (${execOptions.maxBufferBytes} bytes).`,
							exitCode: 1,
							truncated: true,
						});
						return;
					}
					if (typeof errObj.code === "number") {
						resolve({ stdout: outStr, stderr: errStr, exitCode: errObj.code });
						return;
					}
					reject(new Error(`SSH execution failed: ${error.message}`));
				},
			);
		});
}

const VpsInspectAction = oneOf(
	[
		"docker_ps",
		"docker_logs",
		"docker_inspect",
		"docker_stats",
		"systemctl_status",
		"journalctl",
		"disk_usage",
		"memory_usage",
		"ports",
		"uptime",
		"dokploy_status",
	],
	{ description: "Structured read-only inspection action to run on the VPS." },
);

const VpsInspectParams = obj({
	action: VpsInspectAction,
	target: opt(
		str({
			description:
				"Container name/ID (required for docker_logs, docker_inspect) or systemd unit name (required for systemctl_status, optional for journalctl).",
		}),
	),
	tail: opt(
		int({
			minimum: 1,
			maximum: 500,
			description: "Number of log lines to fetch (1-500, default 100) for docker_logs or journalctl.",
		}),
	),
});

const VpsExecParams = obj({
	command: str({ description: "Bounded command to execute on the VPS via SSH." }),
	timeoutMs: opt(
		int({
			minimum: 1000,
			maximum: 120_000,
			description: "Optional command timeout in milliseconds (1000-120000, default 30000).",
		}),
	),
});

function buildInspectCommand(
	action:
		| "docker_ps"
		| "docker_logs"
		| "docker_inspect"
		| "docker_stats"
		| "systemctl_status"
		| "journalctl"
		| "disk_usage"
		| "memory_usage"
		| "ports"
		| "uptime"
		| "dokploy_status",
	target: string | undefined,
	tail: number | undefined,
): { readonly ok: true; readonly command: string } | { readonly ok: false; readonly error: string } {
	const safeTail = Math.max(1, Math.min(500, Math.floor(tail ?? 100)));

	switch (action) {
		case "docker_ps":
			return {
				ok: true,
				command: "docker ps -a --format 'table {{.Names}}\\t{{.Image}}\\t{{.Status}}\\t{{.Ports}}'",
			};
		case "docker_logs": {
			const name = target?.trim() ?? "";
			if (!name || !SAFE_CONTAINER_NAME.test(name)) {
				return {
					ok: false,
					error: `Invalid or missing container target "${target ?? ""}". Must match ${SAFE_CONTAINER_NAME.source}.`,
				};
			}
			return { ok: true, command: `docker logs --tail ${safeTail} --timestamps '${name}'` };
		}
		case "docker_inspect": {
			const name = target?.trim() ?? "";
			if (!name || !SAFE_CONTAINER_NAME.test(name)) {
				return {
					ok: false,
					error: `Invalid or missing container target "${target ?? ""}". Must match ${SAFE_CONTAINER_NAME.source}.`,
				};
			}
			return { ok: true, command: `docker inspect --format '{{json .State}}' '${name}'` };
		}
		case "docker_stats":
			return {
				ok: true,
				command: "docker stats --no-stream --format 'table {{.Name}}\\t{{.CPUPerc}}\\t{{.MemUsage}}\\t{{.MemPerc}}\\t{{.PIDs}}'",
			};
		case "systemctl_status": {
			const unit = target?.trim() ?? "";
			if (!unit || !SAFE_SERVICE_NAME.test(unit)) {
				return {
					ok: false,
					error: `Invalid or missing systemd service target "${target ?? ""}". Must match ${SAFE_SERVICE_NAME.source}.`,
				};
			}
			return { ok: true, command: `systemctl status '${unit}' --no-pager --lines=30` };
		}
		case "journalctl": {
			const unit = target?.trim();
			if (unit !== undefined && unit.length > 0) {
				if (!SAFE_SERVICE_NAME.test(unit)) {
					return {
						ok: false,
						error: `Invalid journalctl unit target "${unit}". Must match ${SAFE_SERVICE_NAME.source}.`,
					};
				}
				return { ok: true, command: `journalctl -u '${unit}' -n ${safeTail} --no-pager` };
			}
			return { ok: true, command: `journalctl -n ${safeTail} --no-pager` };
		}
		case "disk_usage":
			return { ok: true, command: "df -h --total" };
		case "memory_usage":
			return { ok: true, command: "free -h" };
		case "ports":
			return { ok: true, command: "ss -tulpn" };
		case "uptime":
			return { ok: true, command: "uptime && uname -a" };
		case "dokploy_status":
			return {
				ok: true,
				command:
					"docker ps -a --filter 'name=dokploy' --filter 'name=traefik' --format 'table {{.Names}}\\t{{.Status}}\\t{{.Ports}}' && echo '--- DISK ---' && df -h / && echo '--- MEMORY ---' && free -h",
			};
	}
}

function formatSshOutput(header: string, result: SshExecResult): string {
	const parts: string[] = [header];
	if (result.stdout.trim().length > 0) {
		parts.push(result.stdout.trimEnd());
	}
	if (result.stderr.trim().length > 0) {
		parts.push(`[stderr]\n${result.stderr.trimEnd()}`);
	}
	if (result.truncated) {
		parts.push("[output truncated at SSH buffer limit]");
	}
	if (parts.length === 1) {
		parts.push("(no output)");
	}
	return parts.join("\n");
}

/**
 * Creates the `vps-ssh` ToolPack (`vps_inspect` read-only + `vps_exec` bounded write).
 */
export function createVpsSshToolPack(options: VpsSshToolPackOptions): ToolPackDefinition {
	const executor = options.executor ?? createDefaultSshExecutor(options);
	const defaultTimeoutMs = options.commandTimeoutMs ?? DEFAULT_COMMAND_TIMEOUT_MS;
	const maxBufferBytes = options.maxBufferBytes ?? DEFAULT_MAX_BUFFER_BYTES;

	const inspectTool = createTenantScopedTool({
		name: "vps_inspect",
		description:
			"Run a structured, read-only diagnostic check on the VPS via SSH (docker ps/logs/inspect/stats, systemctl status, journalctl, disk/memory usage, listening ports, uptime, or Dokploy/Traefik status). Replay-safe.",
		parameters: VpsInspectParams,
		replay: "safe",
		execute: async (args, _tenant, _api, context): Promise<ToolExecutionResult> => {
			const built = buildInspectCommand(args.action, args.target, args.tail);
			if (!built.ok) {
				return {
					isError: true,
					output: [{ type: "text", text: built.error }],
					details: { action: args.action, rejected: true },
				};
			}

			try {
				const result = await executor(built.command, {
					timeoutMs: defaultTimeoutMs,
					maxBufferBytes,
					signal: context.abortSignal,
				});
				const header = `VPS inspect (${args.action}${args.target ? ` target=${args.target}` : ""}) exit=${result.exitCode}:`;
				return {
					...(result.exitCode !== 0 ? { isError: true } : {}),
					output: [{ type: "text", text: formatSshOutput(header, result) }],
					details: {
						action: args.action,
						exitCode: result.exitCode,
						...(result.truncated ? { truncated: true } : {}),
					},
				};
			} catch (error) {
				return {
					isError: true,
					output: [{ type: "text", text: `VPS inspect failed: ${error instanceof Error ? error.message : String(error)}` }],
					details: { action: args.action },
				};
			}
		},
	});

	const execTool = createTenantScopedTool({
		name: "vps_exec",
		description:
			"Execute a bounded command on the VPS via SSH after passing deterministic catastrophic-command safety checks. Mutating / non-replayable; intended for deliberate remediation steps.",
		parameters: VpsExecParams,
		replay: "unsafe",
		callers: ["model"],
		execute: async (args, _tenant, _api, context): Promise<ToolExecutionResult> => {
			const safety = validateSafeExecCommand(args.command);
			if (!safety.ok) {
				return {
					isError: true,
					output: [{ type: "text", text: `Blocked unsafe VPS command: ${safety.reason}` }],
					details: { blocked: true },
				};
			}

			try {
				const result = await executor(args.command, {
					timeoutMs: args.timeoutMs ?? defaultTimeoutMs,
					maxBufferBytes,
					signal: context.abortSignal,
				});
				const header = `VPS exec exit=${result.exitCode}:`;
				return {
					...(result.exitCode !== 0 ? { isError: true } : {}),
					output: [{ type: "text", text: formatSshOutput(header, result) }],
					details: {
						exitCode: result.exitCode,
						...(result.truncated ? { truncated: true } : {}),
					},
				};
			} catch (error) {
				return {
					isError: true,
					output: [{ type: "text", text: `VPS exec failed: ${error instanceof Error ? error.message : String(error)}` }],
					details: { exitCode: -1 },
				};
			}
		},
	});

	return defineToolPack({
		name: "vps-ssh",
		description: "VPS SSH read-only inspection (`vps_inspect`) and safety-checked command execution (`vps_exec`).",
		tools: [inspectTool, execTool],
	});
}
