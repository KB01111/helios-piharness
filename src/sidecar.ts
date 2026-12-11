/**
 * Sidecar entry point: runs one agent run for an embedding desktop host over stdio.
 *
 *   node sidecar.js            (environment: HELIOS_HARNESS_DATA_DIR, HELIOS_HARNESS_SKILLS_DIR, HELIOS_HARNESS_API_KEY)
 *
 * stdout carries protocol lines only; anything else the process or its libraries print is redirected to stderr
 * so it can never be mistaken for a protocol message.
 */
import path from "node:path";
import { lfLines } from "./embedded/framing.js";
import { runEmbeddedSession } from "./embedded/session.js";
import { EMBEDDED_LIMITS, encodeSidecarMessage, type SidecarMessage } from "./embedded/protocol.js";

async function main(): Promise<number> {
	// If the host is gone its end of the pipe is closed: there is nobody left to tell, so just stop.
	process.stdout.on("error", () => finish(1));
	const protocolOut = process.stdout.write.bind(process.stdout);
	process.stdout.write = ((...args: Parameters<typeof process.stderr.write>) =>
		process.stderr.write(...args)) as typeof process.stdout.write;

	// Writes are ordered, so awaiting the last one proves every earlier message was flushed before exit.
	let lastWrite: Promise<void> = Promise.resolve();
	const write = (message: SidecarMessage): void => {
		lastWrite = new Promise<void>((resolve) => {
			protocolOut(encodeSidecarMessage(message), () => resolve());
		});
	};

	const dataDir = process.env.HELIOS_HARNESS_DATA_DIR;
	const skillsDir = process.env.HELIOS_HARNESS_SKILLS_DIR ?? path.resolve("skills");
	if (!dataDir) {
		write({ type: "error", message: "HELIOS_HARNESS_DATA_DIR is required." });
		await lastWrite;
		return 1;
	}
	const apiKey = process.env.HELIOS_HARNESS_API_KEY;
	// The key is held in memory only: remove it from the environment before any tool or library can read it.
	delete process.env.HELIOS_HARNESS_API_KEY;

	const code = await runEmbeddedSession({
		lines: lfLines(process.stdin, EMBEDDED_LIMITS.maxLineBytes),
		write,
		...(apiKey ? { apiKey } : {}),
		dataDir: path.resolve(dataDir),
		skillsDir: path.resolve(skillsDir),
	});
	await lastWrite;
	return code;
}

function finish(code: number): void {
	if (process.exitCode !== 1) process.exitCode = code;
	// Close the pipe and let Node drain pending reads, including after a host tool reply.
	process.stdin.destroy();
	// An unrelated provider handle must not keep the one-run sidecar alive indefinitely.
	setTimeout(() => process.exit(process.exitCode ?? code), 5_000).unref();
}

main().then(
	finish,
	(error: unknown) => {
		process.stderr.write(`${JSON.stringify({ level: "error", event: "sidecar_failed", message: String(error) })}\n`);
		finish(1);
	},
);
