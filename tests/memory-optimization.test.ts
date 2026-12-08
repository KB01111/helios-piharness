import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { describe, expect, it } from "vitest";
import {
	AppDatabase,
	MemoryConsolidator,
	SqliteMemoryService,
	SqliteTelemetryStore,
	buildRelativeTemporalHints,
	detectHistoricalIntent,
	extractEntities,
	extractTemporalAnchors,
	scoreTemporalAlignment,
	type EmbeddingProvider,
	type FastModelClient,
} from "../src/index.js";
import { buildBipartiteGraph, extractQueryEntities, runEntityPpr } from "../src/memory/graph.js";
import {
	calibrateCosine,
	calibrateLexicalScore,
	fuseRetrievalSignals,
	resolveRankingOptions,
	tokenizeQuery,
} from "../src/memory/retrieval.js";

const T = "tenant-opt";
const U = "user-opt";

describe("Helios optimized memory architecture", () => {
	describe("1. Multi-hop entity-graph Personalized PageRank (PPR)", () => {
		it("bridges 2-hop entity chains across separate memories in pure lexical mode", async () => {
			const appDb = AppDatabase.open({ dbPath: ":memory:" });
			try {
				const memory = new SqliteMemoryService(appDb);
				const hop1 = (await memory.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "org.project.atlas.lead",
					kind: "fact",
					content: "Project Atlas is led by staff engineer Marcus Chen.",
					confidence: 0.92,
				}))!;
				const hop2 = (await memory.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "team.marcus_chen.telemetry_db",
					kind: "fact",
					content: "Marcus Chen's team stores high-volume telemetry analytics in ClickHouse.",
					confidence: 0.91,
				}))!;
				await memory.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "user.coffee",
					kind: "preference",
					content: "Drinks Ethiopian Yirgacheffe pour-over coffee.",
					confidence: 0.9,
				});

				// Query mentions "Project Atlas" and "database", NOT "Marcus Chen" or "ClickHouse"
				const hits = await memory.search(T, U, "What database does Project Atlas use for analytics?", { limit: 5 });
				const ids = hits.map((h) => h.memory.id);
				expect(ids).toContain(hop1.id);
				expect(ids).toContain(hop2.id);
				// Verify the graph lane contributed signal to the 2-hop target
				const hop2Hit = hits.find((h) => h.memory.id === hop2.id);
				expect(hop2Hit?.matchSignals?.graph).toBeGreaterThan(0);

				// With useGraph: false, pure-entity-bridge hops with no direct lexical overlap lose graph signal
				const noGraph = await memory.search(T, U, "Who manages Project Atlas telemetry?", {
					limit: 5,
					useGraph: false,
				});
				expect(noGraph.every((h) => h.matchSignals?.graph === undefined)).toBe(true);
			} finally {
				appDb.close();
			}
		});

		it("extracts proper nouns and technical identifiers in linear time on adversarial input", () => {
			const ents = extractEntities("team.marcus_chen.config", "Dr. Priya Patel uses pg_bouncer and maxRetryCount in us-east-1.");
			const names = ents.map((e) => e.canonicalName);
			expect(names).toContain("priya patel");
			expect(names).toContain("pg bouncer");
			expect(names).toContain("maxretrycount");
			expect(names).toContain("us-east-1");

			const start = performance.now();
			extractEntities("k", "Alpha Beta ".repeat(50_000));
			expect(performance.now() - start).toBeLessThan(200);
		});
	});

	describe("2. Bi-temporal anchors, tightness ranking, and historical-audit routing", () => {
		it("extracts dates/ranges and ranks tighter temporal matches higher", () => {
			const qRange = extractTemporalAnchors("What happened between 2015 and 2016?");
			expect(qRange).toHaveLength(1);
			expect(qRange[0]?.precision).toBe("range");

			const qAug = extractTemporalAnchors("What happened in August 1999?");
			const mDay = extractTemporalAnchors("On August 11, 1999, watched a total solar eclipse.");
			const mYear = extractTemporalAnchors("In 1999, learned Linux networking.");
			const mOther = extractTemporalAnchors("In March 2018, moved to Berlin.");

			const dayScore = scoreTemporalAlignment(qAug, mDay);
			const yearScore = scoreTemporalAlignment(qAug, mYear);
			const conflictScore = scoreTemporalAlignment(qAug, mOther);

			expect(dayScore.matched).toBe(true);
			expect(yearScore.matched).toBe(true);
			expect(dayScore.score).toBeGreaterThan(yearScore.score);
			expect(conflictScore.matched).toBe(false);
			expect(conflictScore.conflict).toBe(true);
		});

		it("retrieves temporal-range memories via SQL temporal anchors even with minimal lexical overlap", async () => {
			const appDb = AppDatabase.open({ dbPath: ":memory:" });
			try {
				const memory = new SqliteMemoryService(appDb);
				const m2015 = (await memory.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "history.alps",
					kind: "episodic",
					content: "In July 2015, hiked Tour du Mont Blanc.",
					confidence: 0.9,
				}))!;
				const m2016 = (await memory.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "history.marathon",
					kind: "episodic",
					content: "In April 2016, completed Vienna marathon.",
					confidence: 0.9,
				}))!;
				await memory.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "history.2024",
					kind: "episodic",
					content: "On 2024-03-15, shipped Durable Engine v1.0.",
					confidence: 0.95,
				});

				const hits = await memory.search(T, U, "What outdoor events happened between 2015 and 2016?", { limit: 5 });
				const top2 = hits.slice(0, 2).map((h) => h.memory.id);
				expect(top2).toContain(m2015.id);
				expect(top2).toContain(m2016.id);
			} finally {
				appDb.close();
			}
		});

		it("auto-routes explicit historical queries to superseded versions while keeping default queries active-only", async () => {
			const appDb = AppDatabase.open({ dbPath: ":memory:" });
			let now = 1_700_000_000_000;
			try {
				const memory = new SqliteMemoryService(appDb, { now: () => now });
				const v1 = (await memory.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "user.package_manager",
					kind: "preference",
					content: "Uses npm as JavaScript package manager.",
					confidence: 0.85,
				}))!;
				now += 10_000;
				const v2 = (await memory.applyMemoryMutation(T, U, {
					op: "SUPERSEDE",
					targetId: v1.id,
					key: "user.package_manager",
					kind: "preference",
					content: "Switched to pnpm for TypeScript monorepos.",
					confidence: 0.92,
				}))!;
				now += 10_000;
				const v3 = (await memory.applyMemoryMutation(T, U, {
					op: "SUPERSEDE",
					targetId: v2.id,
					key: "user.package_manager",
					kind: "preference",
					content: "Migrated from pnpm to bun for fast installs.",
					confidence: 0.96,
				}))!;

				// Verify bi-temporal valid_until was stamped on superseded rows
				expect((await memory.getMemoryById(T, U, v1.id))?.validUntil).toBeDefined();
				expect((await memory.getMemoryById(T, U, v3.id))?.validUntil).toBeUndefined();

				// Present-tense query stays strictly active-only
				const current = await memory.search(T, U, "What JavaScript package manager do I currently use?");
				expect(current.every((h) => h.memory.status === "active")).toBe(true);
				expect(current[0]?.memory.id).toBe(v3.id);

				// Present-tense procedural "before committing" must NOT falsely trigger historical routing
				expect(detectHistoricalIntent("How do I run tests before committing?").isHistorical).toBe(false);

				// Explicit historical query returns superseded predecessors ranked at the top!
				const hist = await memory.search(T, U, "What JavaScript package manager did I use before bun?");
				expect(hist[0]?.memory.status).toBe("superseded");
				expect([v2.id, v1.id]).toContain(hist[0]?.memory.id);

				// Explicit includeSuperseded: false always overrides auto historical routing
				const forcedActive = await memory.search(T, U, "What JavaScript package manager did I use before bun?", {
					includeSuperseded: false,
				});
				expect(forcedActive.every((h) => h.memory.status === "active")).toBe(true);
			} finally {
				appDb.close();
			}
		});
	});

	describe("3. Abstention precision & relevance-gated metadata", () => {
		it("abstains cleanly on unrelated queries even when high-confidence pinned memories exist", async () => {
			const appDb = AppDatabase.open({ dbPath: ":memory:" });
			try {
				const memory = new SqliteMemoryService(appDb);
				await memory.pinMemory(T, U, {
					key: "user.editor",
					content: "Daily driver editor is Neovim with Lua.",
					confidence: 1.0,
				});
				await memory.pinMemory(T, U, {
					key: "user.deploy",
					content: "Never push production migrations on Fridays.",
					confidence: 1.0,
				});

				expect(await memory.search(T, U, "What brand of luxury yacht do I own?")).toEqual([]);
				expect(await memory.search(T, U, "What piano concerto am I rehearsing for Carnegie Hall?")).toEqual([]);
			} finally {
				appDb.close();
			}
		});
	});

	describe("4. Scalability beyond 500 memories & vector matrix cache coherency", () => {
		it("retrieves the oldest pure-semantic needle across 1,000+ memories and stays coherent across sibling instances", async () => {
			const appDb = AppDatabase.open({ dbPath: ":memory:" });
			let now = 1_700_000_000_000;
			const provider: EmbeddingProvider = {
				model: "synth-test-v1",
				async embed(texts) {
					return texts.map((t) => {
						if (t.includes("ObsidianArchive") || t.includes("OrchidQuery")) return [1, 0, 0, 0];
						if (t.includes("UpdatedSignal")) return [0, 1, 0, 0];
						return [0, 0, 0.99, 0.14];
					});
				},
			};

			try {
				const svcA = new SqliteMemoryService(appDb, { now: () => now, embeddingProvider: provider });
				const svcB = new SqliteMemoryService(appDb, { now: () => now, embeddingProvider: provider });

				// Plant oldest pure-semantic needle at index 0, then 650 newer memories (past old LIMIT 500!)
				const needle = (await svcA.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "archive.oldest",
					kind: "fact",
					content: "ObsidianArchive onboarding blueprint.",
					confidence: 0.9,
				}))!;
				for (let i = 0; i < 650; i++) {
					now += 1000;
					await svcA.applyMemoryMutation(T, U, {
						op: "ADD",
						key: `filler.item_${i}`,
						kind: "fact",
						content: `Routine telemetry record number ${i}.`,
						confidence: 0.85,
					});
				}
				await svcA.backfillEmbeddings(T, U, { limit: 1000 });

				// Pure-semantic query with ZERO lexical overlap finds the oldest memory past 500!
				const hits = await svcA.search(T, U, "OrchidQuery", { limit: 5 });
				expect(hits[0]?.memory.id).toBe(needle.id);

				// Sibling instance updates the needle -> svcA's packed vector cache MUST invalidate automatically!
				await svcB.applyMemoryMutation(T, U, {
					op: "UPDATE",
					targetId: needle.id,
					content: "UpdatedSignal replaced old blueprint.",
					confidence: 0.95,
				});
				const afterUpdate = await svcA.search(T, U, "OrchidQuery", { limit: 5 });
				expect(afterUpdate.some((h) => h.memory.id === needle.id)).toBe(false);
			} finally {
				appDb.close();
			}
		});
	});

	describe("5. Recent unconsolidated episodes, GDPR purge, and tenant isolation", () => {
		it("searches unconsolidated episodes when includeEpisodes is true, isolates tenants, and purges on consolidation/forget", async () => {
			const appDb = AppDatabase.open({ dbPath: ":memory:" });
			try {
				const memory = new SqliteMemoryService(appDb);
				const ep = await memory.recordEpisode({
					tenantId: T,
					userId: U,
					conversationId: "conv-live",
					runId: "run-1",
					userMessage: "Temporary staging rotation ticket is SEC-4819 on Thursday.",
					assistantSummary: "Noted SEC-4819.",
					toolTrace: [],
					frictionSignals: [],
					frictionScore: 0,
				});
				await memory.recordEpisode({
					tenantId: "other-tenant",
					userId: U,
					conversationId: "conv-other",
					runId: "run-1",
					userMessage: "Secret ticket SEC-4819 for another tenant.",
					assistantSummary: "Noted.",
					toolTrace: [],
					frictionSignals: [],
					frictionScore: 0,
				});

				// Default search omits unconsolidated episodes
				expect(await memory.search(T, U, "SEC-4819")).toHaveLength(0);

				// includeEpisodes: true finds ONLY this tenant's episode
				const epHits = await memory.search(T, U, "staging rotation ticket SEC-4819", { includeEpisodes: true });
				expect(epHits).toHaveLength(1);
				expect(epHits[0]?.memory.id).toBe(ep.id);
				expect(epHits[0]?.source).toBe("episode");

				// Marking episode consolidated removes it from unconsolidated episode search
				await memory.markEpisodesConsolidated([ep.id]);
				expect(await memory.search(T, U, "SEC-4819", { includeEpisodes: true })).toHaveLength(0);

				// GDPR forgetMemory purges entities, links, relations, and temporal anchors atomically
				const secretMem = (await memory.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "secret.project",
					kind: "fact",
					content: "On 2024-03-15, ZephyrSecret collaborated with OrionSecret.",
					confidence: 0.9,
				}))!;
				expect(
					(appDb.db.prepare("SELECT COUNT(*) AS c FROM memory_entity_links WHERE memory_id = ?").get(secretMem.id) as { c: number }).c,
				).toBeGreaterThan(0);
				expect(
					(appDb.db.prepare("SELECT COUNT(*) AS c FROM memory_temporal_anchors WHERE memory_id = ?").get(secretMem.id) as { c: number }).c,
				).toBeGreaterThan(0);

				expect(await memory.forgetMemory(T, U, secretMem.id)).toBe(true);
				expect(
					(appDb.db.prepare("SELECT COUNT(*) AS c FROM memory_entity_links WHERE memory_id = ?").get(secretMem.id) as { c: number }).c,
				).toBe(0);
				expect(
					(appDb.db.prepare("SELECT COUNT(*) AS c FROM memory_relations WHERE memory_id = ?").get(secretMem.id) as { c: number }).c,
				).toBe(0);
				expect(
					(appDb.db.prepare("SELECT COUNT(*) AS c FROM memory_temporal_anchors WHERE memory_id = ?").get(secretMem.id) as { c: number }).c,
				).toBe(0);
				expect(
					(appDb.db.prepare("SELECT COUNT(*) AS c FROM memory_entities WHERE tenant_id = ? AND canonical_name LIKE '%secret%'").get(T) as { c: number }).c,
				).toBe(0);
			} finally {
				appDb.close();
			}
		});
	});

	describe("6. Streaming feedback weights, access tracking, and upgraded consolidator", () => {
		it("updates feedback weights via streaming formula and ranks higher-utility memories first in core memory", async () => {
			const appDb = AppDatabase.open({ dbPath: ":memory:" });
			try {
				const memory = new SqliteMemoryService(appDb);
				const a = (await memory.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "user.note.a",
					kind: "fact",
					content: "Note A about architecture.",
					confidence: 0.85,
				}))!;
				const b = (await memory.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "user.note.b",
					kind: "fact",
					content: "Note B about architecture.",
					confidence: 0.85,
				}))!;

				await memory.applyFeedback(T, U, [b.id], 1.0, 0.5); // 0.5 -> 0.75
				await memory.applyFeedback(T, U, [a.id], 0.0, 0.5); // 0.5 -> 0.25
				await memory.recordAccess(T, U, [b.id]);

				const bAfter = await memory.getMemoryById(T, U, b.id);
				expect(bAfter?.feedbackWeight).toBeCloseTo(0.75, 5);
				expect(bAfter?.accessCount).toBe(1);

				const core = await memory.getCoreMemory(T, U, 10);
				expect(core[0]?.id).toBe(b.id);
			} finally {
				appDb.close();
			}
		});

		it("consolidator derives topic-specific keys in fallback, auto-supersedes cross-key contradictions, and injects temporal hints", async () => {
			const appDb = AppDatabase.open({ dbPath: ":memory:" });
			try {
				const memory = new SqliteMemoryService(appDb);

				// 1. Model-free fallback keeps distinct preferences under separate topic keys instead of overwriting general
				await memory.recordEpisode({
					tenantId: T,
					userId: U,
					conversationId: "c1",
					runId: "r1",
					userMessage: "I prefer Neovim for coding.",
					assistantSummary: "ok",
					toolTrace: [],
					frictionSignals: [],
					frictionScore: 0,
				});
				await memory.recordEpisode({
					tenantId: T,
					userId: U,
					conversationId: "c1",
					runId: "r2",
					userMessage: "Always use dark mode for editors.",
					assistantSummary: "ok",
					toolTrace: [],
					frictionSignals: [],
					frictionScore: 0,
				});
				const fallback = new MemoryConsolidator({ memory });
				const r1 = await fallback.consolidate(T, U);
				expect(r1.addedIds).toHaveLength(2);
				const keys = (await memory.listMemories(T, U)).map((m) => m.key).sort();
				expect(keys).toEqual(["user.editor", "user.theme"]);

				// 2. Cross-key contradiction guard: fast model emits ADD under drifted key replacing npm -> auto-SUPERSEDE!
				const oldPm = (await memory.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "user.package_manager",
					kind: "preference",
					content: "Prefer npm for JavaScript packages.",
					confidence: 0.9,
				}))!;
				await memory.recordEpisode({
					tenantId: T,
					userId: U,
					conversationId: "c2",
					runId: "r3",
					userMessage: "Yesterday I switched from npm to pnpm; from now on use pnpm.",
					assistantSummary: "Switched.",
					toolTrace: [],
					frictionSignals: [],
					frictionScore: 0,
					createdAt: Date.UTC(2026, 10, 25, 12, 0, 0),
				});

				let capturedPrompt = "";
				const stub: FastModelClient = {
					async completeJson<R>(_sys: string, usr: string) {
						capturedPrompt = usr;
						const plan = {
							operations: [
								{
									op: "ADD",
									key: "tools.js_pkg_manager",
									kind: "preference",
									content: "Switched from npm to pnpm for all JS repos.",
									confidence: 0.95,
								},
							],
						};
						return { rawText: JSON.stringify(plan), parsed: plan as R };
					},
				};
				const consolidator = new MemoryConsolidator({ memory, fastModel: stub });
				const r2 = await consolidator.consolidate(T, U);
				const parsedPrompt = JSON.parse(capturedPrompt) as { episodes: Array<{ temporalHints?: string[] }> };
				expect(parsedPrompt.episodes[0]?.temporalHints).toContain('"yesterday" = 2026-11-24');
				expect(r2.supersededOldIds).toEqual([oldPm.id]);
				expect((await memory.getMemoryById(T, U, oldPm.id))?.status).toBe("superseded");

				// Direct temporal hints helper check
				expect(buildRelativeTemporalHints("Yesterday and last month", Date.UTC(2026, 10, 25))).toEqual([
					'"yesterday" = 2026-11-24',
					'"last month" = 2026-10',
				]);
			} finally {
				appDb.close();
			}
		});

		it("lazily backfills graph and temporal indexes when opening an existing v1/v2 database file", async () => {
			const dir = fs.mkdtempSync(path.join(os.tmpdir(), "helios-v3-mig-"));
			const dbPath = path.join(dir, "app.db");
			try {
				const db1 = AppDatabase.open({ dbPath });
				const mem1 = new SqliteMemoryService(db1);
				await mem1.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "org.project.orion",
					kind: "fact",
					content: "On 2024-03-15, Project Orion was handed to Elena Rostova.",
					confidence: 0.92,
				});
				db1.close();

				// Wipe v3 auxiliary tables as if upgraded from v2
				const raw = new DatabaseSync(dbPath);
				raw.exec("DELETE FROM memory_entity_links; DELETE FROM memory_entities; DELETE FROM memory_temporal_anchors;");
				raw.close();

				const db2 = AppDatabase.open({ dbPath });
				try {
					const mem2 = new SqliteMemoryService(db2);
					const hits = await mem2.search(T, U, "What happened on 2024-03-15?");
					expect(hits[0]?.memory.key).toBe("org.project.orion");
					expect(
						(db2.db.prepare("SELECT COUNT(*) AS c FROM memory_entity_links WHERE tenant_id = ?").get(T) as { c: number }).c,
					).toBeGreaterThan(0);
				} finally {
					db2.close();
				}
			} finally {
				fs.rmSync(dir, { recursive: true, force: true });
			}
		});
	});

	describe("7. Retrieval calibration, targeted cache coherency, overflow scaling, and PPR hygiene", () => {
		it("enforces token-boundary lexical matching, avoids PascalCase over-splitting, and keeps fusion strictly monotonic above 0.85", () => {
			// Mid-word substrings ("own" inside "known", "car" inside "discard") must not fabricate lexical matches
			const midWord = calibrateLexicalScore({
				bm25Magnitude: 0,
				query: "What luxury yacht do I own?",
				queryTokens: tokenizeQuery("What luxury yacht do I own?"),
				docKey: "notes.general",
				docContent: "Well-known shipping lanes near the coast.",
			});
			expect(midWord).toBe(0);
			// Positive control: a whole-token match must still score > 0, so a matcher that returns no matches for
			// every document cannot pass the mid-word check above.
			const wholeWord = calibrateLexicalScore({
				bm25Magnitude: 0,
				query: "What luxury yacht do I own?",
				queryTokens: tokenizeQuery("What luxury yacht do I own?"),
				docKey: "notes.general",
				docContent: "Luxury yacht maintenance log.",
			});
			expect(wholeWord).toBeGreaterThan(0);

			// PascalCase brands stay one token in queries; lower-initial camelCase identifiers split for prose recall
			const tsTokens = tokenizeQuery("TypeScript repositories");
			expect(tsTokens).toContain("typescript");
			expect(tsTokens).not.toContain("type");
			expect(tsTokens).not.toContain("script");

			const camelTokens = tokenizeQuery("maxRetryCount config");
			expect(camelTokens).toContain("maxretrycount");
			expect(camelTokens).toContain("retry");
			expect(camelTokens).toContain("count");

			// calibrateCosine suppresses near-floor noise and hits 1.0 at ceiling; fusion preserves ordering above ceiling
			expect(calibrateCosine(0.64, 0.618, 0.773)).toBeLessThan(0.15);
			expect(calibrateCosine(0.773, 0.618, 0.773)).toBeCloseTo(1, 6);
			// Interior cosines must stay positively ranked and strictly increase (a step function returning 0 below the
			// ceiling and 1 at it would still pass the endpoint assertions above).
			const interiorLow = calibrateCosine(0.68, 0.618, 0.773);
			const interiorHigh = calibrateCosine(0.72, 0.618, 0.773);
			expect(interiorLow).toBeGreaterThan(0);
			expect(interiorHigh).toBeGreaterThan(interiorLow);

			// fuseRetrievalSignals must stay strictly monotonic above ceiling and when adding graph/temporal signals above 0.85
			const opts = resolveRankingOptions();
			const now = 1_700_000_000_000;
			const mem = { confidence: 0.95, pinned: false, evidenceCount: 3, updatedAt: now };
			const atCeiling = fuseRetrievalSignals(
				{ lexical: 0.65, cosine: 0.78, graph: 0, temporal: 0, cosineCalibration: { floor: 0.618, ceiling: 0.773 } },
				mem,
				now,
				opts,
			);
			const baseScore = fuseRetrievalSignals(
				{ lexical: 0.65, cosine: 0.86, graph: 0, temporal: 0, cosineCalibration: { floor: 0.618, ceiling: 0.773 } },
				mem,
				now,
				opts,
			);
			expect(baseScore).toBeGreaterThan(atCeiling);
			const withGraph = fuseRetrievalSignals(
				{ lexical: 0.65, cosine: 0.86, graph: 0.28, temporal: 0, cosineCalibration: { floor: 0.618, ceiling: 0.773 } },
				mem,
				now,
				opts,
			);
			const withTemporal = fuseRetrievalSignals(
				{ lexical: 0.65, cosine: 0.86, graph: 0.28, temporal: 0.85, cosineCalibration: { floor: 0.618, ceiling: 0.773 } },
				mem,
				now,
				opts,
			);
			expect(baseScore).toBeGreaterThan(0.85);
			expect(withGraph).toBeGreaterThan(baseScore);
			expect(withTemporal).toBeGreaterThan(withGraph);
		});

		it("eliminates PPR self-echo and bridges forward-only from stronger seeds to 2-hop targets", () => {
			const graph = buildBipartiteGraph([
				{ memoryId: "m_solo", entityId: "e_coffee", canonicalName: "ethiopian yirgacheffe", weight: 1.15 },
				{ memoryId: "m_hop1", entityId: "e_kestrel", canonicalName: "kestrel api", weight: 1.15 },
				{ memoryId: "m_hop1", entityId: "e_horizon", canonicalName: "horizon cluster", weight: 1.15 },
				{ memoryId: "m_hop2", entityId: "e_horizon", canonicalName: "horizon cluster", weight: 1.15 },
				{ memoryId: "m_hop2", entityId: "e_aurora", canonicalName: "aurora postgresql", weight: 1.15 },
			]);

			// Single seed with no matching query entity must produce zero self-echo
			const solo = runEntityPpr(graph, {
				queryEntities: [],
				seedMemories: [{ memoryId: "m_solo", seedScore: 0.55 }],
			});
			expect(solo.scores.get("m_solo")).toBeUndefined();

			// Stronger hop-1 bridges forward to hop-2; weaker hop-2 does not echo backward into hop-1
			const bridged = runEntityPpr(graph, {
				queryEntities: [{ canonicalName: "kestrel api", displayName: "Kestrel API", type: "entity", weight: 1.15 }],
				seedMemories: [
					{ memoryId: "m_hop1", seedScore: 0.88 },
					{ memoryId: "m_hop2", seedScore: 0.52 },
				],
			});
			expect(bridged.scores.get("m_hop2")).toBeGreaterThan(0.3);
			expect(bridged.scores.get("m_hop1")).toBeUndefined();
			expect(bridged.bestBridgeByMemory.get("m_hop2")?.seedMemoryId).toBe("m_hop1");
			expect(bridged.bestBridgeByMemory.get("m_hop1")).toBeUndefined();
		});

		it("detects broad past-tense historical queries while keeping present-tense procedural queries active-only", () => {
			for (const q of [
				"What did I use before bun?",
				"Which tool did we adopt before Biome?",
				"Where did I live before Berlin?",
				"Before we switched to Envoy, what handled routing?",
				"What was our initial cloud setup?",
				"What did Envoy replace?",
			]) {
				expect(detectHistoricalIntent(q).isHistorical, q).toBe(true);
			}
			for (const q of [
				"How do I run tests before committing?",
				"What should I check before deploying to production?",
				"What database do I currently use?",
			]) {
				expect(detectHistoricalIntent(q).isHistorical, q).toBe(false);
			}
		});

		it("streams overflow vectors beyond maxVectorCandidates and honors maxBackfillPerSearch: 0 (read-only search)", async () => {
			const appDb = AppDatabase.open({ dbPath: ":memory:" });
			let now = 1_700_000_000_000;
			const embedCalls: string[][] = [];
			const provider: EmbeddingProvider = {
				model: "overflow-test-v1",
				async embed(texts) {
					embedCalls.push([...texts]);
					return texts.map((t) => {
						if (t.includes("AncientBlueprint") || t.includes("SecretLookup")) return [1, 0, 0, 0];
						return [0, 1, 0, 0];
					});
				},
			};
			try {
				const writer = new SqliteMemoryService(appDb, { now: () => now, embeddingProvider: provider });
				const oldest = (await writer.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "archive.ancient",
					kind: "fact",
					content: "AncientBlueprint stored first.",
					confidence: 0.9,
				}))!;
				for (let i = 0; i < 60; i++) {
					now += 1000;
					await writer.applyMemoryMutation(T, U, {
						op: "ADD",
						key: `filler.k_${i}`,
						kind: "fact",
						content: `Routine filler item ${i}.`,
						confidence: 0.85,
					});
				}
				await writer.backfillEmbeddings(T, U, { limit: 100 });

				// Cap RAM cache to 20 rows across 61 memories: oldest needle sits in overflow page and must still rank #1!
				const capped = new SqliteMemoryService(appDb, {
					now: () => now,
					embeddingProvider: provider,
					maxVectorCandidates: 20,
				});
				const hits = await capped.search(T, U, "SecretLookup", { limit: 5 });
				expect(hits[0]?.memory.id).toBe(oldest.id);

				// Read-only search mode (maxBackfillPerSearch: 0) never writes embeddings during search()
				const unembedded = (await writer.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "fresh.unembedded",
					kind: "fact",
					content: "Brand new unembedded memory.",
					confidence: 0.9,
				}))!;
				const readOnly = new SqliteMemoryService(appDb, {
					now: () => now,
					embeddingProvider: provider,
					maxBackfillPerSearch: 0,
				});
				embedCalls.length = 0;
				await readOnly.search(T, U, "SecretLookup", { limit: 5 });
				expect(embedCalls).toEqual([["SecretLookup"]]); // query only, zero doc backfills
				expect(
					(appDb.db.prepare("SELECT COUNT(*) AS c FROM memory_embeddings WHERE memory_id = ?").get(unembedded.id) as { c: number }).c,
				).toBe(0);
			} finally {
				appDb.close();
			}
		});

		it("keeps vector and graph caches warm across telemetry, episode, and access writes while invalidating on raw SQL mutations", async () => {
			const appDb = AppDatabase.open({ dbPath: ":memory:" });
			const telemetry = new SqliteTelemetryStore(appDb);
			let now = 1_700_000_000_000;
			const provider: EmbeddingProvider = {
				model: "cache-test-v1",
				async embed(texts) {
					return texts.map((t) => (t.includes("Alpha") || t.includes("QueryA") ? [1, 0, 0, 0] : [0, 1, 0, 0]));
				},
			};
			try {
				const memory = new SqliteMemoryService(appDb, { now: () => now, embeddingProvider: provider });
				const m = (await memory.applyMemoryMutation(T, U, {
					op: "ADD",
					key: "proj.alpha",
					kind: "fact",
					content: "Project Alpha runs on Rust.",
					confidence: 0.92,
				}))!;
				await memory.backfillEmbeddings(T, U, { limit: 10 });

				// Warm caches
				expect((await memory.search(T, U, "QueryA"))[0]?.memory.id).toBe(m.id);
				const internal = memory as unknown as {
					vectorStamp(): string;
					graphStamp(): string;
					vectorCache: Map<string, unknown>;
					graphCache: Map<string, unknown>;
				};
				const stampBefore = internal.vectorStamp();
				const graphStampBefore = internal.graphStamp();
				const vectorCacheEntryBefore = [...internal.vectorCache.values()][0];
				const graphCacheEntryBefore = [...internal.graphCache.values()][0];
				expect(vectorCacheEntryBefore).toBeDefined();
				expect(graphCacheEntryBefore).toBeDefined();

				// Unrelated writes (telemetry, episodes, recordAccess) must NOT invalidate memory vector/graph caches
				await telemetry.recordToolInvocation({
					tenantId: T,
					userId: U,
					conversationId: "c1",
					callId: "call-1",
					toolName: "memory_search",
					isError: false,
					durationMs: 5,
					createdAt: now,
				});
				await memory.recordEpisode({
					tenantId: T,
					userId: U,
					conversationId: "c1",
					runId: "r1",
					userMessage: "hello",
					assistantSummary: "hi",
					toolTrace: [],
					frictionSignals: [],
					frictionScore: 0,
				});
				now += 5_000;
				await memory.recordAccess(T, U, [m.id]);

				expect(internal.vectorStamp()).toBe(stampBefore);
				expect(internal.graphStamp()).toBe(graphStampBefore);

				// Vector-only search after recordAccess must return fresh access metadata while reusing cached scope objects
				const afterAccess = await memory.search(T, U, "QueryA");
				expect(afterAccess[0]?.memory.id).toBe(m.id);
				expect(afterAccess[0]?.memory.accessCount).toBe(1);
				expect(afterAccess[0]?.memory.lastAccessedAt).toBe(now);
				expect([...internal.vectorCache.values()][0]).toBe(vectorCacheEntryBefore);
				expect([...internal.graphCache.values()][0]).toBe(graphCacheEntryBefore);

				// Raw SQL mutation on longterm_memories MUST invalidate caches immediately
				appDb.db.prepare("UPDATE longterm_memories SET content = 'Project Beta runs on Go.' WHERE id = ?").run(m.id);
				expect(internal.vectorStamp()).not.toBe(stampBefore);
				// The graph cache is keyed off the same memory revision: a stale graph stamp would keep serving
				// pre-mutation entity links forever.
				expect(internal.graphStamp()).not.toBe(graphStampBefore);
				const afterRawSql = await memory.search(T, U, "QueryA");
				expect(afterRawSql).toHaveLength(0);
			} finally {
				appDb.close();
			}
		});
	});

	describe("8. Regression suite for PR review findings", () => {
		it("preserves negation tokens, enforces token-bounded exact phrase bonus, keeps vectorWeight=1 monotonic above ceiling, and indexes long episodes", async () => {
			// Negation tokens must survive query tokenization
			const negTokens = tokenizeQuery("Do not use yarn, no global installs, nor sudo");
			expect(negTokens).toContain("not");
			expect(negTokens).toContain("no");
			expect(negTokens).toContain("nor");

			// Exact phrase bonus must require token boundaries ("car battery" must not get exact-phrase bonus on "racecar battery")
			const exactPhrase = calibrateLexicalScore({
				bm25Magnitude: 0,
				query: "car battery",
				queryTokens: tokenizeQuery("car battery"),
				docKey: "notes.auto",
				docContent: "Replaced the car battery last winter.",
			});
			const midWordPhrase = calibrateLexicalScore({
				bm25Magnitude: 0,
				query: "car battery",
				queryTokens: tokenizeQuery("car battery"),
				docKey: "notes.auto",
				docContent: "Replaced the racecar battery last winter.",
			});
			expect(exactPhrase).toBeGreaterThan(midWordPhrase);
			// Equal token coverage with the phrase in reverse order: only the exact-phrase bonus can separate them,
			// so this fails if the bonus is dropped entirely.
			const reorderedPhrase = calibrateLexicalScore({
				bm25Magnitude: 0,
				query: "car battery",
				queryTokens: tokenizeQuery("car battery"),
				docKey: "notes.auto",
				docContent: "Replaced the battery before the car last winter.",
			});
			expect(exactPhrase).toBeGreaterThan(reorderedPhrase);
			// Same token coverage as midWordPhrase but without the raw "car battery" substring: bounded matching must
			// score them identically, while an unbounded haystack.includes would wrongly boost "racecar battery".
			const noPhraseSubstring = calibrateLexicalScore({
				bm25Magnitude: 0,
				query: "car battery",
				queryTokens: tokenizeQuery("car battery"),
				docKey: "notes.auto",
				docContent: "Replaced the racecar | battery last winter.",
			});
			expect(midWordPhrase).toBe(noPhraseSubstring);

			// Above-ceiling monotonicity must hold even when vectorWeight === 1
			const opts = resolveRankingOptions({ vectorWeight: 1 });
			const now = 1_700_000_000_000;
			const mem = { confidence: 0.9, pinned: false, evidenceCount: 1, updatedAt: now };
			const cos90 = fuseRetrievalSignals(
				{ lexical: 0, cosine: 0.9, graph: 0, temporal: 0, cosineCalibration: { floor: 0.618, ceiling: 0.773 } },
				mem,
				now,
				opts,
			);
			const cos95 = fuseRetrievalSignals(
				{ lexical: 0, cosine: 0.95, graph: 0, temporal: 0, cosineCalibration: { floor: 0.618, ceiling: 0.773 } },
				mem,
				now,
				opts,
			);
			expect(cos95).toBeGreaterThan(cos90);

			// Long unconsolidated episode (user message alone exceeds the 40,000-char split-index budget) must still
			// match keywords in assistantSummary via the per-field indexing branch
			const appDb = AppDatabase.open({ dbPath: ":memory:" });
			try {
				const memory = new SqliteMemoryService(appDb);
				const ep = await memory.recordEpisode({
					tenantId: T,
					userId: U,
					conversationId: "conv-long",
					runId: "run-long",
					userMessage: `${"Background log line detailing routine metrics. ".repeat(900)}`,
					assistantSummary: "Resolved deployment ticket ZIRCON-9921 in staging.",
					toolTrace: [],
					frictionSignals: [],
					frictionScore: 0,
				});
				const hits = await memory.search(T, U, "ZIRCON-9921 staging", { includeEpisodes: true });
				expect(hits.some((h) => h.memory.id === ep.id)).toBe(true);
			} finally {
				appDb.close();
			}
		});

		it("filters weak single-word stored entities in queries and selects best individual seed bridge in PPR", () => {
			// Weak single-word heading (weight 0.58) must be filtered even when capitalized in query
			const knownNames = new Set<string>(["bus", "clickhouse"]);
			const knownWeights = new Map<string, number>([
				["bus", 0.58],
				["clickhouse", 1.0],
			]);
			const queryEnts = extractQueryEntities("Where does Bus store ClickHouse metrics?", knownNames, knownWeights);
			const names = queryEnts.map((e) => e.canonicalName);
			expect(names).not.toContain("bus");
			expect(names).toContain("clickhouse");

			// bestBridgeByMemory should pick the individually strongest seed path, not an aggregate of two weaker seeds.
			// The two weak seeds jointly outweigh m_s3 after degree dampening, so an aggregate-based picker would
			// choose them, while each one individually stays below m_s3.
			const graph = buildBipartiteGraph([
				// Target linked to e_weak via two weaker seeds (m_s1, m_s2) AND to e_strong via one stronger seed (m_s3)
				{ memoryId: "m_s1", entityId: "e_weak", canonicalName: "weak shared", weight: 1.0 },
				{ memoryId: "m_s2", entityId: "e_weak", canonicalName: "weak shared", weight: 1.0 },
				{ memoryId: "m_s3", entityId: "e_strong", canonicalName: "strong shared", weight: 1.0 },
				{ memoryId: "m_target", entityId: "e_weak", canonicalName: "weak shared", weight: 1.0 },
				{ memoryId: "m_target", entityId: "e_strong", canonicalName: "strong shared", weight: 1.0 },
			]);
			const ppr = runEntityPpr(graph, {
				queryEntities: [],
				seedMemories: [
					{ memoryId: "m_s1", seedScore: 0.7 },
					{ memoryId: "m_s2", seedScore: 0.7 },
					{ memoryId: "m_s3", seedScore: 0.8 },
				],
			});
			const bridge = ppr.bestBridgeByMemory.get("m_target");
			expect(bridge?.seedMemoryId).toBe("m_s3");
			expect(bridge?.bridgeScore).toBeGreaterThan(0);
		});

		it("guards historical intent against present-tense 'use to' and 'before <gerund>' and extracts replacement hints accurately", () => {
			for (const q of [
				"What command can I use to inspect memory?",
				"What do I use to format TypeScript?",
				"What should I check before upgrading Node?",
				"What should I check before upgrading to Node?",
				"What should I check before the upgrade?",
			]) {
				expect(detectHistoricalIntent(q).isHistorical, q).toBe(false);
			}
			for (const q of ["What did I use to run?", "What didn't we use to automate?"]) {
				expect(detectHistoricalIntent(q).isHistorical, q).toBe(true);
			}

			const replacedWith = detectHistoricalIntent("What did I use before replacing npm with Bun?");
			expect(replacedWith.isHistorical).toBe(true);
			expect(replacedWith.excludeCurrentHintTokens).toEqual(["bun"]);

			const bareReplacing = detectHistoricalIntent("What did I use before replacing npm?");
			expect(bareReplacing.isHistorical).toBe(true);
			expect(bareReplacing.excludeCurrentHintTokens).toEqual([]);

			expect(detectHistoricalIntent("What did I use before bun?")).toEqual({
				isHistorical: true,
				excludeCurrentHintTokens: ["bun"],
			});
			expect(detectHistoricalIntent("Before we switched to Envoy, what handled routing?")).toEqual({
				isHistorical: true,
				excludeCurrentHintTokens: ["envoy"],
			});
			expect(detectHistoricalIntent("What did we run before upgrading to Node?")).toEqual({
				isHistorical: true,
				excludeCurrentHintTokens: ["node"],
			});
		});

		it("handles unembedded prefix rows in overflow paging, corrupt/zero first vector blobs, read-only legacy scopes, partial temporal-only backfills, and concurrent forget during embed", async () => {
			// 1. Overflow pagination with an unembedded newest prefix row and maxVectorCandidates: 1
			{
				const appDb = AppDatabase.open({ dbPath: ":memory:" });
				let now = 1_700_000_000_000;
				const provider: EmbeddingProvider = {
					model: "overflow-unembedded-v1",
					async embed(texts) {
						return texts.map((t) => (t.includes("TargetNeedle") || t.includes("FindNeedle") ? [1, 0, 0, 0] : [0, 1, 0, 0]));
					},
				};
				try {
					const writer = new SqliteMemoryService(appDb, { now: () => now, embeddingProvider: provider });
					const target = (await writer.applyMemoryMutation(T, U, {
						op: "ADD",
						key: "k.target",
						kind: "fact",
						content: "TargetNeedle lives at offset 1.",
						confidence: 0.9,
					}))!;
					await writer.backfillEmbeddings(T, U, { limit: 10 });
					now += 10_000;
					// Newer memory left unembedded sits at offset 0 (the entire maxVectorCandidates=1 prefix)
					await writer.applyMemoryMutation(T, U, {
						op: "ADD",
						key: "k.newer_unembedded",
						kind: "fact",
						content: "Unembedded newer item.",
						confidence: 0.9,
					});

					const reader = new SqliteMemoryService(appDb, {
						now: () => now,
						embeddingProvider: provider,
						maxVectorCandidates: 1,
						maxBackfillPerSearch: 0,
					});
					const hits = await reader.search(T, U, "FindNeedle", { limit: 5 });
					expect(hits[0]?.memory.id).toBe(target.id);
				} finally {
					appDb.close();
				}
			}

			// 2. Corrupt/zero first vector blob must not poison packed matrix dim for valid subsequent vectors
			{
				const appDb = AppDatabase.open({ dbPath: ":memory:" });
				let now = 1_700_000_000_000;
				const provider: EmbeddingProvider = {
					model: "corrupt-dim-v1",
					async embed(texts) {
						return texts.map((t) => (t.includes("ValidSignal") || t.includes("QuerySignal") ? [1, 0, 0, 0] : [0, 1, 0, 0]));
					},
				};
				try {
					const writer = new SqliteMemoryService(appDb, { now: () => now, embeddingProvider: provider });
					const validMem = (await writer.applyMemoryMutation(T, U, {
						op: "ADD",
						key: "k.valid",
						kind: "fact",
						content: "ValidSignal memory.",
						confidence: 0.9,
					}))!;
					now += 10_000;
					const badMem = (await writer.applyMemoryMutation(T, U, {
						op: "ADD",
						key: "k.bad",
						kind: "fact",
						content: "Corrupt zero vector memory.",
						confidence: 0.9,
					}))!;
					await writer.backfillEmbeddings(T, U, { limit: 10 });
					// Overwrite newest row's embedding with a 2-dim zero vector (keeps content_hash intact)
					const zeroBlob = new Uint8Array(new Float32Array([0, 0]).buffer);
					appDb.db
						.prepare("UPDATE memory_embeddings SET dim = 2, vector = ? WHERE memory_id = ?")
						.run(zeroBlob, badMem.id);

					const reader = new SqliteMemoryService(appDb, {
						now: () => now,
						embeddingProvider: provider,
						maxBackfillPerSearch: 0,
					});
					const hits = await reader.search(T, U, "QuerySignal", { limit: 5 });
					expect(hits[0]?.memory.id).toBe(validMem.id);
				} finally {
					appDb.close();
				}
			}

			// 3. Read-only search (maxBackfillPerSearch: 0) skips graph/temporal backfill; default mode backfills missing entities even when temporal anchors exist
			{
				const appDb = AppDatabase.open({ dbPath: ":memory:" });
				try {
					const writer = new SqliteMemoryService(appDb);
					await writer.applyMemoryMutation(T, U, {
						op: "ADD",
						key: "org.project.vega",
						kind: "fact",
						content: "On 2024-03-15, Project Vega launched with Elena Rostova.",
						confidence: 0.92,
					});
					// Wipe entity links & temporal anchors
					appDb.db.exec("DELETE FROM memory_entity_links; DELETE FROM memory_entities; DELETE FROM memory_temporal_anchors;");

					const readOnly = new SqliteMemoryService(appDb, { maxBackfillPerSearch: 0 });
					await readOnly.search(T, U, "Project Vega 2024-03-15");
					expect(
						(appDb.db.prepare("SELECT COUNT(*) AS c FROM memory_entity_links").get() as { c: number }).c,
					).toBe(0);
					expect(
						(appDb.db.prepare("SELECT COUNT(*) AS c FROM memory_temporal_anchors").get() as { c: number }).c,
					).toBe(0);

					// Now leave a temporal anchor present while entity links remain empty -> default search MUST still backfill entity links
					const memRow = appDb.db.prepare("SELECT id FROM longterm_memories LIMIT 1").get() as { id: string };
					appDb.db
						.prepare(
							"INSERT INTO memory_temporal_anchors (memory_id, tenant_id, user_id, label, start_ms, end_ms, precision) VALUES (?, ?, ?, ?, ?, ?, ?)",
						)
						.run(memRow.id, T, U, "2024-03-15", Date.UTC(2024, 2, 15), Date.UTC(2024, 2, 16) - 1, "day");
					const defaultSvc = new SqliteMemoryService(appDb);
					await defaultSvc.search(T, U, "Project Vega");
					expect(
						(appDb.db.prepare("SELECT COUNT(*) AS c FROM memory_entity_links WHERE memory_id = ?").get(memRow.id) as { c: number }).c,
					).toBeGreaterThan(0);
				} finally {
					appDb.close();
				}
			}

			// 4. Concurrent forgetMemory during async provider.embed() must not leak the deleted memory or pin a stale cache stamp
			{
				const appDb = AppDatabase.open({ dbPath: ":memory:" });
				let releaseEmbed!: () => void;
				let embedStarted!: () => void;
				const embedStartedPromise = new Promise<void>((r) => {
					embedStarted = r;
				});
				const embedGate = new Promise<void>((r) => {
					releaseEmbed = r;
				});
				let calls = 0;
				const provider: EmbeddingProvider = {
					model: "race-test-v1",
					async embed(texts) {
						calls += 1;
						// Pause on the first document-embed call so forgetMemory runs mid-flight
						if (calls === 2) {
							embedStarted();
							await embedGate;
						}
						return texts.map((t) => (t.includes("EphemeralSecret") || t.includes("FindSecret") ? [1, 0, 0, 0] : [0, 1, 0, 0]));
					},
				};
				try {
					const memory = new SqliteMemoryService(appDb, { embeddingProvider: provider });
					const ephemeral = (await memory.applyMemoryMutation(T, U, {
						op: "ADD",
						key: "k.ephemeral",
						kind: "fact",
						content: "EphemeralSecret token.",
						confidence: 0.92,
					}))!;
					const survivor = (await memory.applyMemoryMutation(T, U, {
						op: "ADD",
						key: "k.survivor",
						kind: "fact",
						content: "Unrelated note.",
						confidence: 0.9,
					}))!;

					const searchPromise = memory.search(T, U, "FindSecret", { limit: 5 });
					await embedStartedPromise;
					// Concurrently delete ephemeral while provider.embed is in flight
					expect(await memory.forgetMemory(T, U, ephemeral.id)).toBe(true);
					releaseEmbed();

					const firstHits = await searchPromise;
					expect(firstHits.some((h) => h.memory.id === ephemeral.id)).toBe(false);

					// The post-embed scope must have been reloaded coherently: the deleted row's text may neither
					// linger in the cached stale list nor be re-embedded by a later search.
					const cacheInternals = memory as unknown as {
						vectorCache: Map<string, { stale: Array<{ row: { id: string }; text: string }> }>;
					};
					const cachedStale = [...cacheInternals.vectorCache.values()].flatMap((scope) => scope.stale);
					expect(cachedStale.map((entry) => entry.row.id)).not.toContain(ephemeral.id);
					expect(cachedStale.map((entry) => entry.text).join(" ")).not.toContain("EphemeralSecret");

					// Subsequent search must also remain coherent (cache not pinned to a stale stamp)
					const secondHits = await memory.search(T, U, "FindSecret", { limit: 5 });
					expect(secondHits.some((h) => h.memory.id === ephemeral.id)).toBe(false);

					// The surviving memory must still be retrievable: a race that left the scope unusable would fail here.
					const survivorHits = await memory.search(T, U, "Unrelated note", { limit: 5 });
					expect(survivorHits.some((h) => h.memory.id === survivor.id)).toBe(true);
				} finally {
					appDb.close();
				}
			}
		});
	});
});

describe("PR #15 follow-up review regressions", () => {
	it("keeps procedural / present-tense phrasing active-only and handles dotted replacements", () => {
		for (const q of [
			"What did the script do before exiting?",
			"What did I run before committing?",
			"How does the cache work at first glance?",
		]) {
			expect(detectHistoricalIntent(q).isHistorical, q).toBe(false);
		}
		expect(detectHistoricalIntent("What did we use at first?").isHistorical).toBe(true);
		expect(detectHistoricalIntent("What did I use before bun?").isHistorical).toBe(true);
		const dotted = detectHistoricalIntent("What did I use before replacing Node.js with Deno?");
		expect(dotted.isHistorical).toBe(true);
		expect(dotted.excludeCurrentHintTokens).toContain("deno");

		// "before … from X to Y" must hint the current state (Y), not the historical answer (X).
		expect(detectHistoricalIntent("What did I use before transitioning from Bun to pnpm?")).toEqual({
			isHistorical: true,
			excludeCurrentHintTokens: ["pnpm"],
		});
		// Incidental past-tense wording must not turn a procedural "initially" question historical.
		expect(detectHistoricalIntent("I was wondering, what should I do initially?").isHistorical).toBe(false);
		expect(detectHistoricalIntent("Where was the service initially deployed?").isHistorical).toBe(true);
		expect(detectHistoricalIntent("What should I check before switching from Jest to Vitest?").isHistorical).toBe(false);
	});

	it("isolates the exact-phrase bonus and respects supplementary-plane boundaries", () => {
		const score = (doc: string) =>
			calibrateLexicalScore({
				bm25Magnitude: 0,
				query: "car battery",
				queryTokens: tokenizeQuery("car battery"),
				docKey: "notes.auto",
				docContent: doc,
			});
		const exact = score("Replaced the car battery last winter.");
		expect(score("Replaced the \u{20000}car battery last winter.")).toBeLessThan(exact);
		expect(score("Replaced the car (battery) last winter.")).toBeLessThan(exact);
	});
});
