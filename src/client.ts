/**
 * @fileoverview The client that routes chat completions to providers.
 *
 * A model is named as `<provider>/<model>`, such as `openai/gpt-5-mini`: the
 * client creates the provider for the part before the first slash on first
 * use and passes it the rest as the model name.
 *
 * ```ts
 * const client = new Client({openai: {apiKey: openaiApiKey}});
 * const response = await client.chat.completions.create({
 *   model: 'openai/gpt-5-mini',
 *   messages: [{role: 'user', content: 'Hello!'}],
 * });
 * console.log(response.choices[0]?.message.content);
 * ```
 *
 * Given `Tool`s, made with `tool`, as `tools` and a `max_turns`, a request
 * runs the tool calls that the model makes until it answers.
 */

import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionRequest,
  ChatCompletionTool,
  Message,
  ProviderRequestParams,
  RequestOptions,
} from './framework/chat.js';
import {ProviderFactory, unsupportedProviderError} from './provider.js';
import type {Provider, ProviderConfig} from './provider.js';
import {Tool, Tools} from './utilities/tooling.js';

const THINK_START_TAG = '<think>';
const THINK_END_TAG = '</think>';

/** The configuration of each provider, by provider key. */
export type ProviderConfigs = Readonly<Record<string, ProviderConfig>>;

/**
 * Returns the provider that a `<provider>/<model>` model names, and the
 * provider's name for the model.
 */
export type ModelResolver = (
  model: string,
) => Promise<[provider: Provider, model: string]>;

/**
 * A chat completions client for every supported provider.
 *
 * The client creates each provider once, on the first request that needs it,
 * and concurrent first requests share that provider.
 */
export class Client {
  /** The chat API. */
  readonly chat = new Chat((model) => this.resolveModel(model));
  private readonly providerConfigs = new Map<string, ProviderConfig>();
  /** The providers created, or being created, by provider key. */
  private readonly providers = new Map<string, Promise<Provider>>();

  /**
   * Throws a `TypeError` if a key of `providerConfigs` is not a supported
   * provider.
   *
   * @param providerConfigs The configuration of each provider, by provider
   *     key, such as `{openai: {apiKey}}`. Every built-in provider takes a
   *     `baseURL`, the server to send its requests to in place of the
   *     provider's API, and an `apiKey`. Without them, a built-in provider
   *     reads its base URL and API key from the environment. A provider
   *     without an entry gets an empty configuration.
   */
  constructor(providerConfigs: ProviderConfigs = {}) {
    this.configure(providerConfigs);
  }

  /**
   * Sets the configuration of providers. Each entry replaces the provider's
   * previous configuration, and a provider created earlier is created again,
   * with its new configuration, by the next request that needs it. Throws a
   * `TypeError`, before changing anything, if a key is not a supported
   * provider.
   *
   * @param providerConfigs The configuration of each provider, by provider
   *     key.
   */
  configure(providerConfigs: ProviderConfigs): void {
    const entries = Object.entries(providerConfigs);
    for (const [providerKey] of entries) {
      checkProviderKey(providerKey);
    }
    for (const [providerKey, config] of entries) {
      this.providerConfigs.set(providerKey, {...config});
      this.providers.delete(providerKey);
    }
  }

  /**
   * Returns the provider that `model` names, creating it on first use, and
   * the provider's name for the model. Only the first slash separates the
   * two, so the model name can contain slashes.
   */
  private async resolveModel(
    model: string,
  ): Promise<[provider: Provider, model: string]> {
    const separator = model.indexOf('/');
    if (separator <= 0 || separator === model.length - 1) {
      throw new TypeError(
        `Invalid model "${model}"; expected the format ` +
          '"<provider>/<model>", such as "openai/gpt-5-mini".',
      );
    }
    const providerKey = model.slice(0, separator);
    checkProviderKey(providerKey);
    return [await this.getProvider(providerKey), model.slice(separator + 1)];
  }

  /**
   * Returns the provider, creating it on first use. The promise is cached
   * before the creation finishes, so concurrent first requests share it. A
   * failed creation is not kept, and a later request tries again.
   */
  private getProvider(providerKey: string): Promise<Provider> {
    const existing = this.providers.get(providerKey);
    if (existing !== undefined) {
      return existing;
    }
    const created = ProviderFactory.createProvider(
      providerKey,
      this.providerConfigs.get(providerKey),
    );
    this.providers.set(providerKey, created);
    created.catch(() => {
      if (this.providers.get(providerKey) === created) {
        this.providers.delete(providerKey);
      }
    });
    return created;
  }
}

/** The chat API of a client. */
export class Chat {
  /** The chat completions API. */
  readonly completions: Completions;

  /** @param resolveModel Returns the provider and model name of a model. */
  constructor(resolveModel: ModelResolver) {
    this.completions = new Completions(resolveModel);
  }
}

/** The chat completions API of a client. */
export class Completions {
  /** @param resolveModel Returns the provider and model name of a model. */
  constructor(private readonly resolveModel: ModelResolver) {}

  /**
   * Streams a chat completion. Only the definitions of the `tools` go to the
   * model, and the caller runs the tool calls.
   *
   * The promise rejects with a `TypeError` if the request has `max_turns` or
   * invalid tools, and rejects if the provider cannot be created or cannot
   * stream; the stream throws the provider's errors while it runs.
   *
   * @param request The request, with `stream: true`.
   * @param options Options for this request, such as an abort signal, which
   *     also stops the stream.
   * @return The chunks of the completion, in order.
   */
  create(
    request: ChatCompletionRequest & {stream: true},
    options?: RequestOptions,
  ): Promise<AsyncIterable<ChatCompletionChunk>>;

  /**
   * Creates a chat completion.
   *
   * With both `tools` and `max_turns`, it runs the automatic tool loop: while
   * the model calls tools, it runs the calls with `Tools.executeTools` and
   * sends the results back, making at most `max_turns` requests. The final
   * response keeps the earlier responses in its `intermediate_responses`,
   * and its first choice keeps the messages that the loop added to the
   * conversation in its `intermediate_messages`. When the last request still
   * calls tools, its response comes back with the calls not run. Without
   * `max_turns`, only the definitions of the tools go to the model, and the
   * caller runs the calls.
   *
   * A response whose content starts with a `<think>...</think>` block, as
   * some reasoning models write it, gets that block's text as its
   * `reasoning_content` and the rest as its content.
   *
   * The promise rejects with a `TypeError` if `request.model` is not a model
   * of a supported provider, if the tools are invalid, if `max_turns` comes
   * with a function tool that is a definition without a function, or if the
   * tool loop gets a call that it cannot run; with a `RangeError` if
   * `max_turns` is not a positive integer; and with a `GenAIError` if the
   * provider's SDK is not installed or the provider fails to create the
   * completion. The error of a tool function that fails passes through.
   *
   * @param request The request, whose `model` is `<provider>/<model>`.
   * @param options Options for this request, such as an abort signal.
   * @return The completion.
   */
  create(
    request: ChatCompletionRequest & {stream?: false | null},
    options?: RequestOptions,
  ): Promise<ChatCompletion>;

  /**
   * Creates a chat completion, or with `stream: true` streams it, as the
   * other signatures describe.
   */
  create(
    request: ChatCompletionRequest,
    options?: RequestOptions,
  ): Promise<ChatCompletion | AsyncIterable<ChatCompletionChunk>>;

  async create(
    request: ChatCompletionRequest,
    options?: RequestOptions,
  ): Promise<ChatCompletion | AsyncIterable<ChatCompletionChunk>> {
    // The provider gets the other parameters; max_turns is the client's own.
    const {model, messages, stream, max_turns: maxTurns, ...params} = request;
    checkMaxTurns(maxTurns, stream);
    let tools: Tools | undefined;
    if (params.tools != null) {
      tools = new Tools(params.tools);
      if (maxTurns != null) {
        checkToolFunctions(params.tools);
      }
      // The provider gets plain definitions, without the Tools' functions.
      params.tools = tools.definitions();
    }
    const [provider, modelName] = await this.resolveModel(model);
    if (stream) {
      return provider.chatCompletionsCreateStream(
        modelName,
        messages,
        params,
        options,
      );
    }
    if (tools !== undefined && maxTurns != null) {
      return this.runToolLoop(
        provider,
        modelName,
        messages,
        tools,
        maxTurns,
        params,
        options,
      );
    }
    const response = await provider.chatCompletionsCreate(
      modelName,
      messages,
      params,
      options,
    );
    return extractThinkingContent(response);
  }

  /**
   * Runs the automatic tool loop: while the model calls tools, runs the calls
   * and sends their results back, making at most `maxTurns` requests.
   *
   * @param provider The provider of the model.
   * @param model The provider's name for the model.
   * @param messages The conversation before the loop, which the loop does not
   *     modify.
   * @param tools The tools whose calls to run.
   * @param maxTurns The most requests to make.
   * @param params The other request parameters, including the tool
   *     definitions.
   * @param options Options for each request.
   * @return The final response, as `create` describes it.
   */
  private async runToolLoop(
    provider: Provider,
    model: string,
    messages: readonly Message[],
    tools: Tools,
    maxTurns: number,
    params: ProviderRequestParams,
    options: RequestOptions | undefined,
  ): Promise<ChatCompletion> {
    const earlierResponses: ChatCompletion[] = [];
    const addedMessages: Message[] = [];
    let conversation = messages;
    for (let turn = 1; ; turn++) {
      const response = extractThinkingContent(
        await provider.chatCompletionsCreate(
          model,
          conversation,
          params,
          options,
        ),
      );
      const choice = response.choices[0];
      if (choice !== undefined) {
        addedMessages.push(choice.message);
      }
      if (!choice?.message.tool_calls?.length || turn >= maxTurns) {
        response.intermediate_responses = earlierResponses;
        if (choice !== undefined) {
          choice.intermediate_messages = addedMessages;
        }
        return response;
      }
      earlierResponses.push(response);
      const toolMessages = await tools.executeTools(choice.message.tool_calls);
      addedMessages.push(...toolMessages);
      // Each request gets an array of its own, which later turns leave as is.
      conversation = [...conversation, choice.message, ...toolMessages];
    }
  }
}

/**
 * Throws unless `maxTurns` is unset or can run a tool loop: a `TypeError` if
 * the request streams, and a `RangeError` if `maxTurns` is not a positive
 * integer.
 */
function checkMaxTurns(
  maxTurns: number | null | undefined,
  stream: boolean | null | undefined,
): void {
  if (maxTurns == null) {
    return;
  }
  if (stream) {
    throw new TypeError(
      'stream: true cannot be combined with max_turns: run the tool loop ' +
        'without streaming, or stream and run the tool calls yourself.',
    );
  }
  if (!Number.isInteger(maxTurns) || maxTurns < 1) {
    throw new RangeError(
      `max_turns must be a positive integer, got ${maxTurns}.`,
    );
  }
}

/**
 * Throws a `TypeError` if a function tool is a definition without a
 * function, whose calls the tool loop could not run.
 */
function checkToolFunctions(tools: readonly ChatCompletionTool[]): void {
  for (const tool of tools) {
    if (tool.type === 'function' && !(tool instanceof Tool)) {
      throw new TypeError(
        `The tool loop cannot run tool "${tool.function.name}", a definition ` +
          'without a function: make it with tool(), or leave out max_turns ' +
          'and run the tool calls yourself.',
      );
    }
  }
}

/** Throws a `TypeError` unless `providerKey` is a supported provider. */
function checkProviderKey(providerKey: string): void {
  if (!ProviderFactory.getSupportedProviders().includes(providerKey)) {
    throw unsupportedProviderError(providerKey);
  }
}

/**
 * Moves a leading `<think>` block into each message's reasoning.
 *
 * Some reasoning models write their reasoning into the content as
 * `<think>...</think>` before the answer. The block's text becomes the
 * message's `reasoning_content`, after any reasoning the provider returned
 * separately, and the answer after the block becomes its content.
 *
 * @param response The completion, which is modified in place.
 * @return The same completion.
 */
function extractThinkingContent(response: ChatCompletion): ChatCompletion {
  for (const {message} of response.choices) {
    const content = (message.content ?? '').trimStart();
    const end = content.indexOf(THINK_END_TAG);
    if (!content.startsWith(THINK_START_TAG) || end === -1) {
      continue;
    }
    let reasoning = content.slice(THINK_START_TAG.length, end).trim();
    if (message.reasoning_content) {
      reasoning = `${message.reasoning_content}\n\n${reasoning}`;
    }
    message.reasoning_content = reasoning;
    message.content = content.slice(end + THINK_END_TAG.length).trim();
  }
  return response;
}
