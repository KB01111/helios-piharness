/** Splits stdin into lines on LF only (U+2028/U+2029 are legal inside JSON strings) with a hard size cap. */
export async function* lfLines(input: AsyncIterable<Buffer | string>, maxBytes: number): AsyncGenerator<string> {
	let pending: Buffer[] = [];
	let size = 0;
	let overflow = false;
	for await (const raw of input) {
		let chunk = typeof raw === "string" ? Buffer.from(raw, "utf8") : raw;
		while (chunk.length > 0) {
			const end = chunk.indexOf(0x0a);
			const part = end === -1 ? chunk : chunk.subarray(0, end);
			if (!overflow) {
				size += part.length;
				if (size > maxBytes) {
					overflow = true;
					pending = [];
				} else {
					pending.push(part);
				}
			}
			if (end === -1) break;
			if (overflow) throw new Error("A host line exceeded the size limit.");
			yield Buffer.concat(pending).toString("utf8");
			pending = [];
			size = 0;
			chunk = chunk.subarray(end + 1);
		}
	}
	if (overflow) throw new Error("A host line exceeded the size limit.");
	if (size > 0) yield Buffer.concat(pending).toString("utf8");
}
