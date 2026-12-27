import { anthropicMessagesApi } from "@earendil-works/pi-ai/api/anthropic-messages.lazy";
import { openAICompletionsApi } from "@earendil-works/pi-ai/api/openai-completions.lazy";
import { openAIResponsesApi } from "@earendil-works/pi-ai/api/openai-responses.lazy";
import { createProvider, getSupportedThinkingLevels, type MutableModels } from "@earendil-works/pi-ai/models";
import { ANTHROPIC_MODELS } from "@earendil-works/pi-ai/providers/anthropic.models";
import { OPENAI_MODELS } from "@earendil-works/pi-ai/providers/openai.models";
import type { Api, Model, ThinkingLevelMap, Message, TranscriptContext } from "@earendil-works/pi-ai";
import type { ModelSpec, ThinkingLevelSetting } from "../contracts/harness-port.js";

/**
 * A single model served by one endpoint the embedding application already chose and authenticated
 * (an OpenAI Responses, OpenAI-compatible Chat Completions or Anthropic Messages endpoint).
 *
 * Plain JSON only: no Pi AI types cross this boundary. The API key is part of the config so it can live
 * in memory only; it is never logged and never part of a `ModelSpec`.
 */
export interface CustomProviderConfig {
	/** Provider id used in model specs (`<id>:<modelId>`). Letters, digits, `-` and `_` only. */
	readonly id: string;
	readonly displayName?: string;
	readonly api: "openai-responses" | "openai-completions" | "anthropic-messages";
	/** Endpoint root, e.g. `https://api.openai.com/v1` or `http://127.0.0.1:8321/v1`. */
	readonly baseUrl: string;
	/** Credential sent to `baseUrl` and nowhere else. Empty for keyless local servers. */
	readonly apiKey?: string;
	readonly modelId: string;
	readonly modelName?: string;
	readonly contextWindow?: number;
	readonly maxTokens?: number;
	readonly reasoning?: boolean;
	/** Overrides the catalog for compatible endpoints. A null value marks an unsupported level.
	 * Anthropic endpoints with explicit effort strings use adaptive thinking. */
	readonly thinkingLevelMap?: Partial<Record<ThinkingLevelSetting, string | null>>;
	readonly temperature?: number;
}

const ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;
const DEFAULT_CONTEXT_WINDOW = 128_000;
const DEFAULT_MAX_TOKENS = 16_384;

function positiveInt(value: number | undefined, fallback: number): number {
	return typeof value === "number" && Number.isFinite(value) && value > 0 ? Math.max(1, Math.floor(value)) : fallback;
}

function isLoopbackHost(hostname: string): boolean {
	const host = hostname.toLowerCase();
	return host === "localhost" || host === "127.0.0.1" || host === "::1" || host === "[::1]";
}

/** Throws on a malformed config. Exported so hosts can reject bad input before any process work happens. */
export function validateCustomProvider(config: CustomProviderConfig): void {
	if (!ID_PATTERN.test(config.id)) throw new Error("customProvider.id must be 1-64 letters, digits, '-' or '_'");
	if (!config.modelId.trim()) throw new Error("customProvider.modelId must not be empty");
	let url: URL;
	try {
		url = new URL(config.baseUrl);
	} catch {
		throw new Error("customProvider.baseUrl must be an absolute URL");
	}
	if (url.protocol !== "https:" && url.protocol !== "http:") {
		throw new Error("customProvider.baseUrl must be http(s)");
	}
	if (url.protocol === "http:" && !isLoopbackHost(url.hostname)) {
		throw new Error("customProvider.baseUrl must use https unless targeting localhost");
	}
	if (url.username || url.password) throw new Error("customProvider.baseUrl must not contain credentials");
	if (
		config.temperature !== undefined &&
		(typeof config.temperature !== "number" || !Number.isFinite(config.temperature) || config.temperature < 0 || config.temperature > 2)
	) {
		throw new Error("customProvider.temperature must be between 0 and 2");
	}
}

/**
 * The endpoint root each SDK expects. Hosts store OpenAI-style roots that end in `/v1`; the Anthropic SDK appends
 * `/v1/messages` itself, so a trailing `/v1` would be doubled.
 */
export function normalizeBaseUrl(api: CustomProviderConfig["api"], baseUrl: string): string {
	const trimmed = baseUrl.trim().replace(/\/+$/, "");
	return api === "anthropic-messages" ? trimmed.replace(/\/v1$/, "") : trimmed;
}

/** The `ModelSpec` the main (and fast) model of a harness using this provider should have. */
export function customProviderModelSpec(config: CustomProviderConfig): ModelSpec {
	return { provider: config.id, modelId: config.modelId };
}

function customModel(config: CustomProviderConfig, baseUrl: string): Model<Api> {
	const catalog: Readonly<Record<string, Model<Api>>> =
		config.api === "anthropic-messages" ? ANTHROPIC_MODELS : OPENAI_MODELS;
	const known = Object.hasOwn(catalog, config.modelId) ? catalog[config.modelId] : undefined;
	const matching = known?.api === config.api ? known : undefined;
	const catalogThinkingLevels = matching?.thinkingLevelMap;
	const thinkingLevelMap: ThinkingLevelMap | undefined = config.thinkingLevelMap === undefined
		? catalogThinkingLevels
		: { ...catalogThinkingLevels, ...config.thinkingLevelMap };
	const adaptive = config.api === "anthropic-messages" && (
		(matching?.compat as Model<"anthropic-messages">["compat"])?.forceAdaptiveThinking === true ||
		Object.entries(config.thinkingLevelMap ?? {}).some(([level, effort]) => level !== "off" && typeof effort === "string")
	);
	return {
		id: config.modelId,
		name: config.modelName ?? config.modelId,
		api: config.api,
		provider: config.id,
		baseUrl,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: positiveInt(config.contextWindow, DEFAULT_CONTEXT_WINDOW),
		maxTokens: positiveInt(config.maxTokens, DEFAULT_MAX_TOKENS),
		reasoning: config.reasoning ?? false,
		...(thinkingLevelMap === undefined ? {} : { thinkingLevelMap }),
		...(adaptive ? { compat: { forceAdaptiveThinking: true } } : {}),
	};
}

function assertThinkingLevel(model: Model<Api>, level: ThinkingLevelSetting): void {
	if (!getSupportedThinkingLevels(model).includes(level)) {
		throw new Error(`The selected model does not support thinkingLevel "${level}".`);
	}
}

export function validateCustomThinkingLevel(config: CustomProviderConfig, level: ThinkingLevelSetting): void {
	assertThinkingLevel(customModel(config, config.baseUrl), level);
}

/** Registers the provider and its single model on `models`. */
export function registerCustomProvider(
	models: MutableModels,
	config: CustomProviderConfig,
	chatHistory?: readonly { readonly user: string; readonly assistant: string }[],
): void {
	validateCustomProvider(config);
	// `setProvider` is an upsert: refuse to silently replace a built-in or previously registered provider.
	if (models.getProvider(config.id) !== undefined) {
		throw new Error(`A provider with id "${config.id}" is already registered.`);
	}
	const baseUrl = normalizeBaseUrl(config.api, config.baseUrl);
	const baseStreams =
		config.api === "anthropic-messages"
			? anthropicMessagesApi()
			: config.api === "openai-responses"
				? openAIResponsesApi()
				: openAICompletionsApi();
	const configuredKey = config.apiKey?.trim() || undefined;
	const keyless = configuredKey === undefined && (config.api === "openai-completions" || config.api === "openai-responses");
	// Pi's OpenAI transport requires an SDK key. The fetch adapter removes the header for a
	// keyless compatible server before any request is sent.
	const apiKey = keyless ? "helios-no-credential" : configuredKey;
	const origin = new URL(baseUrl).origin;
	const fetchSelected: typeof fetch = async (input, init) => {
		const request = new Request(input, { ...init, redirect: "error" });
		if (new URL(request.url).origin !== origin) {
			throw new Error("The model request did not target the selected provider.");
		}
		if (keyless) request.headers.delete("authorization");
		return fetch(request);
	};
	const requestOptions = (options?: Record<string, unknown>) => ({
		...(config.temperature === undefined ? {} : { temperature: config.temperature }),
		...options,
		fetch: fetchSelected,
	});
	// Keep system sections first. Copy the transcript so retries never prepend history twice.
	const withHistory = (context: TranscriptContext): TranscriptContext => {
		if (!chatHistory?.length) return context;
		const history: Message[] = [];
		for (const turn of chatHistory) {
			history.push(
				{ role: "user", content: turn.user, timestamp: 0 },
				{
					role: "assistant", content: [{ type: "text", text: turn.assistant }],
					api: config.api, provider: config.id, model: config.modelId, timestamp: 0, stopReason: "stop",
					usage: {
						input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
				},
			);
		}
		const messages = [...context.messages];
		const start = messages.findIndex((message) => message.role !== "system");
		messages.splice(start < 0 ? messages.length : start, 0, ...history);
		return { ...context, messages };
	};
	const streams = {
		...baseStreams,
		stream: (model: never, context: never, options?: Record<string, unknown>) =>
			(baseStreams.stream as (m: never, c: TranscriptContext, o?: Record<string, unknown>) => unknown)(
				model, withHistory(context), requestOptions(options),
			) as never,
		streamSimple: (model: never, context: never, options?: Record<string, unknown>) => {
			if (typeof options?.reasoning === "string") {
				assertThinkingLevel(model, options.reasoning as ThinkingLevelSetting);
			}
			return (baseStreams.streamSimple as (m: never, c: TranscriptContext, o?: Record<string, unknown>) => unknown)(
				model, withHistory(context), requestOptions(options),
			) as never;
		},
	};
	models.setProvider(
		createProvider({
			id: config.id,
			name: config.displayName ?? config.id,
			baseUrl,
			auth: {
				apiKey: {
					name: `${config.displayName ?? config.id} API key`,
					resolve: async () => ({ auth: { ...(apiKey ? { apiKey } : {}), baseUrl } }),
				},
			},
			models: [customModel(config, baseUrl)],
			api: streams,
		}),
	);
}
