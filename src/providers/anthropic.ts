/**
 * @fileoverview The Anthropic provider, on the official `@anthropic-ai/sdk`.
 *
 * `AnthropicMessageConverter` converts the OpenAI-format conversation into the
 * Messages API format, and the API's responses and stream events back:
 *
 * - System and developer messages, wherever they are, become the `system`
 *   prompt. The caller's messages are not modified.
 * - Tool calls become `tool_use` blocks and tool messages `tool_result`
 *   blocks. Consecutive messages of one role merge, so the results of
 *   parallel tool calls share one user message.
 * - `image_url` parts become image blocks, from base64 data URLs or http(s)
 *   URLs.
 * - Every `tool_use` block of a response becomes a tool call, and `thinking`
 *   blocks become the message's `reasoning_content`.
 * - A `json_schema` `response_format` becomes the format of `output_config`,
 *   with its schema in the subset of JSON Schema that Anthropic takes, as the
 *   SDK's `transformJSONSchema` converts it. Anthropic has no JSON output
 *   without a schema, so a `json_object` format throws.
 *
 * ```ts
 * const client = new Client({anthropic: {apiKey: anthropicApiKey}});
 * const response = await client.chat.completions.create({
 *   model: 'anthropic/claude-sonnet-4-5',
 *   messages: [{role: 'user', content: 'Hello!'}],
 * });
 * ```
 *
 * Without a `baseURL` or an `apiKey`, the SDK reads them from the
 * `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY` environment variables.
 * The API requires `max_tokens`, so requests without it get a default of
 * 4096. Other parameters pass through, so Anthropic's own parameters, such as
 * `thinking`, work too.
 */

import {Anthropic, AnthropicError, type ClientOptions} from '@anthropic-ai/sdk';
import {transformJSONSchema} from '@anthropic-ai/sdk/lib/transform-json-schema';
import {clientCreationError, errorMessage, requestError} from '../errors.js';
import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionMessage,
  ChatCompletionMessageToolCall,
  ChatCompletionTool,
  ChoiceDelta,
  CompletionUsage,
  ContentPart,
  Message,
  ProviderRequestParams,
  RequestOptions,
  ResponseFormat,
  Role,
  ToolChoice,
} from '../framework/chat.js';
import {
  contentText,
  isRecord,
  parseArguments,
  parseDataUrl,
  withoutUnsetValues,
} from '../framework/converter.js';
import {Provider} from '../provider.js';

/** The name of the provider in error messages. */
const PROVIDER_NAME = 'Anthropic';
/** The key of the provider, as in `<provider>/<model>` models. */
const PROVIDER_KEY = 'anthropic';
const DEFAULT_MAX_TOKENS = 4096;
const SYSTEM_ROLES: ReadonlySet<Role> = new Set(['system', 'developer']);
const FINISH_REASONS: ReadonlyMap<string, string> = new Map([
  ['end_turn', 'stop'],
  ['stop_sequence', 'stop'],
  ['pause_turn', 'stop'],
  ['max_tokens', 'length'],
  ['model_context_window_exceeded', 'length'],
  ['tool_use', 'tool_calls'],
  ['refusal', 'content_filter'],
]);
const TOOL_CHOICES: ReadonlyMap<string, string> = new Map([
  ['auto', 'auto'],
  ['required', 'any'],
  ['none', 'none'],
]);

/**
 * The configuration of an Anthropic provider: the options of the SDK client,
 * such as `baseURL`, `apiKey`, `timeout`, and `maxRetries`.
 */
export type AnthropicProviderConfig = ClientOptions;

/** The system prompt and the messages of a Messages API request. */
export interface AnthropicRequestMessages {
  /**
   * The texts of the system and developer messages, or undefined without
   * them.
   */
  system: string | undefined;
  /** The other messages, in the Messages API format. */
  messages: Anthropic.MessageParam[];
}

/** A user or assistant message of a Messages API request. */
type ConversationMessage = Extract<
  Anthropic.MessageParam,
  {role: 'user' | 'assistant'}
>;

/** A stream event of the type `T`. */
type StreamEvent<T extends Anthropic.RawMessageStreamEvent['type']> = Extract<
  Anthropic.RawMessageStreamEvent,
  {type: T}
>;

/** The token counts that Anthropic reports in a response or stream event. */
interface AnthropicUsage {
  input_tokens?: number | null;
  output_tokens?: number | null;
  cache_creation_input_tokens?: number | null;
  cache_read_input_tokens?: number | null;
  output_tokens_details?: {thinking_tokens?: number | null} | null;
}

/** What one Anthropic stream has reported so far. */
interface StreamState {
  /** The message ID, from the `message_start` event. */
  id: string;
  /** The model, from the `message_start` event. */
  model: string;
  /** When the message started, in Unix seconds. */
  created: number;
  /**
   * The token usage of the `message_start` event, which holds the prompt
   * token counts.
   */
  startUsage: AnthropicUsage | undefined;
  /**
   * The tool call index of each `tool_use` block, by content block index:
   * Anthropic counts every content block, the OpenAI format only the tool
   * calls.
   */
  toolCallIndexes: Map<number, number>;
}

/** Converts between canonical messages and the Anthropic Messages API. */
export class AnthropicMessageConverter {
  /**
   * Converts messages into the system prompt and messages of a request.
   * Throws a `TypeError` if a message has content or tool call arguments that
   * the Messages API cannot take.
   *
   * @param messages The conversation, which is not modified.
   * @return The system prompt and the other messages.
   */
  convertRequest(messages: readonly Message[]): AnthropicRequestMessages {
    const systemTexts: string[] = [];
    const converted: ConversationMessage[] = [];
    for (const message of messages) {
      if (SYSTEM_ROLES.has(message.role)) {
        const text = contentText(message.content);
        if (text) {
          systemTexts.push(text);
        }
        continue;
      }
      let entry: ConversationMessage;
      if (message.role === 'assistant') {
        entry = {role: 'assistant', content: assistantBlocks(message)};
      } else if (message.role === 'tool') {
        entry = {role: 'user', content: [toolResultBlock(message)]};
      } else {
        entry = {role: 'user', content: userContent(message.content)};
      }
      if (entry.content.length === 0) {
        continue;
      }
      const previous = converted.at(-1);
      if (previous?.role === entry.role) {
        previous.content = [
          ...asBlocks(previous.content),
          ...asBlocks(entry.content),
        ];
      } else {
        converted.push(entry);
      }
    }
    return {
      system: systemTexts.join('\n\n') || undefined,
      messages: converted,
    };
  }

  /**
   * Converts OpenAI request parameters into Messages API parameters.
   *
   * `max_completion_tokens` becomes `max_tokens`, which defaults to 4096;
   * `stop` becomes `stop_sequences`; function tools, `tool_choice`, and
   * `parallel_tool_calls` take the Anthropic format; and a `json_schema`
   * `response_format` becomes the format of `output_config`, unless
   * `output_config` has one. Parameters that are null are left out, and the
   * others pass through. Throws a `TypeError` if `tool_choice` or
   * `response_format` has an unsupported value.
   *
   * @param params The request parameters in the OpenAI format.
   * @return New request parameters for `messages.create`.
   */
  convertParameters(params: ProviderRequestParams): Record<string, unknown> {
    const {
      max_tokens: maxTokens,
      max_completion_tokens: maxCompletionTokens,
      stop,
      tools,
      tool_choice: toolChoice,
      parallel_tool_calls: parallelToolCalls,
      response_format: responseFormat,
      ...others
    } = params;
    const request: Record<string, unknown> = withoutUnsetValues(others);
    request.max_tokens =
      maxTokens ?? (maxCompletionTokens || DEFAULT_MAX_TOKENS);
    if (stop != null) {
      request.stop_sequences = typeof stop === 'string' ? [stop] : [...stop];
    }
    if (tools?.length) {
      request.tools = tools.map(anthropicTool);
    }
    if (toolChoice != null || parallelToolCalls === false) {
      const choice = anthropicToolChoice(toolChoice ?? 'auto');
      if (parallelToolCalls === false && choice.type !== 'none') {
        choice.disable_parallel_tool_use = true;
      }
      request.tool_choice = choice;
    }
    const format =
      responseFormat == null ? undefined : outputFormat(responseFormat);
    if (format !== undefined) {
      const outputConfig = isRecord(request.output_config)
        ? request.output_config
        : {};
      request.output_config = {
        ...outputConfig,
        format: outputConfig.format ?? format,
      };
    }
    return request;
  }

  /**
   * Converts a Messages API response into a canonical completion.
   *
   * @param response The message that `messages.create` returned.
   * @return The completion, with the text blocks as the content, the thinking
   *     blocks as the reasoning, and every `tool_use` block as a tool call.
   */
  convertResponse(response: Anthropic.Message): ChatCompletion {
    const texts: string[] = [];
    const thoughts: string[] = [];
    const toolCalls: ChatCompletionMessageToolCall[] = [];
    for (const block of response.content) {
      if (block.type === 'text') {
        texts.push(block.text);
      } else if (block.type === 'thinking') {
        thoughts.push(block.thinking);
      } else if (block.type === 'tool_use') {
        toolCalls.push({
          id: block.id,
          type: 'function',
          function: {name: block.name, arguments: JSON.stringify(block.input)},
        });
      }
    }
    const message: ChatCompletionMessage = {
      role: 'assistant',
      content: texts.join('') || null,
    };
    if (thoughts.length > 0) {
      message.reasoning_content = thoughts.join('\n\n');
    }
    if (toolCalls.length > 0) {
      message.tool_calls = toolCalls;
    }
    return {
      id: response.id,
      object: 'chat.completion',
      created: unixTime(),
      model: response.model,
      choices: [
        {index: 0, message, finish_reason: finishReason(response.stop_reason)},
      ],
      usage: completionUsage(response.usage),
    };
  }

  /**
   * Converts the events of a Messages API stream into canonical chunks.
   *
   * @param events The events that `messages.create` streamed.
   * @return The chunks, for the events that report anything: pings and the
   *     ends of content blocks give none.
   */
  async *convertStream(
    events: AsyncIterable<Anthropic.RawMessageStreamEvent>,
  ): AsyncGenerator<ChatCompletionChunk> {
    const state: StreamState = {
      id: '',
      model: '',
      created: 0,
      startUsage: undefined,
      toolCallIndexes: new Map(),
    };
    for await (const event of events) {
      const chunk = convertStreamEvent(event, state);
      if (chunk !== undefined) {
        yield chunk;
      }
    }
  }
}

/** Chat completions through the Anthropic Messages API. */
export class AnthropicProvider extends Provider {
  /** The SDK client. */
  readonly client: Anthropic;
  /** The converter between canonical messages and the Messages API. */
  readonly converter = new AnthropicMessageConverter();

  /**
   * Creates the SDK client. Throws a `GenAIError` if the SDK rejects the
   * configuration.
   */
  constructor(config: AnthropicProviderConfig = {}) {
    super();
    try {
      this.client = new Anthropic(config);
    } catch (error) {
      if (error instanceof AnthropicError) {
        throw clientCreationError(PROVIDER_NAME, PROVIDER_KEY, error);
      }
      throw error;
    }
  }

  override async chatCompletionsCreate(
    model: string,
    messages: readonly Message[],
    params: ProviderRequestParams = {},
    options?: RequestOptions,
  ): Promise<ChatCompletion> {
    const request = this.request(model, messages, params);
    let response: Anthropic.Message;
    try {
      response = await this.client.messages.create(
        {...request, stream: false},
        options,
      );
    } catch (error) {
      if (error instanceof AnthropicError) {
        throw requestError(PROVIDER_NAME, PROVIDER_KEY, error);
      }
      throw error;
    }
    return this.converter.convertResponse(response);
  }

  override async *chatCompletionsCreateStream(
    model: string,
    messages: readonly Message[],
    params: ProviderRequestParams = {},
    options?: RequestOptions,
  ): AsyncGenerator<ChatCompletionChunk> {
    const request = this.request(model, messages, params);
    try {
      const events = await this.client.messages.create(
        {...request, stream: true},
        options,
      );
      yield* this.converter.convertStream(events);
    } catch (error) {
      if (error instanceof AnthropicError) {
        throw requestError(PROVIDER_NAME, PROVIDER_KEY, error);
      }
      throw error;
    }
  }

  /** Returns the body of a request, apart from `stream`. */
  private request(
    model: string,
    messages: readonly Message[],
    params: ProviderRequestParams,
  ): Anthropic.MessageCreateParamsNonStreaming {
    const {system, messages: requestMessages} =
      this.converter.convertRequest(messages);
    // The parameters pass through as they are, for the API to check.
    return {
      ...this.converter.convertParameters(params),
      model,
      messages: requestMessages,
      ...(system === undefined ? {} : {system}),
    } as Anthropic.MessageCreateParamsNonStreaming;
  }
}

/** Returns user content as a string or as Anthropic content blocks. */
function userContent(
  content: Message['content'],
): string | Anthropic.ContentBlockParam[] {
  if (!content || typeof content === 'string') {
    return content || '';
  }
  return content.flatMap((part) => {
    const block = contentBlock(part);
    return block === undefined ? [] : [block];
  });
}

/**
 * Returns an OpenAI content part as an Anthropic block, or undefined for an
 * empty text part, which Anthropic rejects. Throws a `TypeError` for a part
 * that is not a text part or an image with a base64 data URL or an http(s)
 * URL.
 */
function contentBlock(
  part: ContentPart,
): Anthropic.TextBlockParam | Anthropic.ImageBlockParam | undefined {
  if (part.type === 'text') {
    return part.text ? {type: 'text', text: part.text} : undefined;
  }
  if (part.type !== 'image_url') {
    // Callers may send part types that the canonical types do not know.
    const {type} = part as {type: unknown};
    throw new TypeError(
      `Unsupported content part type for Anthropic: ${JSON.stringify(type)}.`,
    );
  }
  const {url} = part.image_url;
  const dataUrl = parseDataUrl(url);
  if (dataUrl !== undefined) {
    return {
      type: 'image',
      source: {
        type: 'base64',
        // The API rejects the media types that it does not take.
        media_type:
          dataUrl.mediaType as Anthropic.Base64ImageSource['media_type'],
        data: dataUrl.data,
      },
    };
  }
  if (url.startsWith('http://') || url.startsWith('https://')) {
    return {type: 'image', source: {type: 'url', url}};
  }
  throw new TypeError(
    'Unsupported image URL for Anthropic: expected a base64 data URL or an ' +
      `http(s) URL, got ${JSON.stringify(url.slice(0, 80))}.`,
  );
}

/** Returns an assistant message as text and `tool_use` blocks. */
function assistantBlocks(message: Message): Anthropic.ContentBlockParam[] {
  const blocks: Anthropic.ContentBlockParam[] = [];
  const text = contentText(message.content);
  if (text) {
    blocks.push({type: 'text', text});
  }
  for (const toolCall of message.tool_calls ?? []) {
    blocks.push({
      type: 'tool_use',
      id: toolCall.id,
      name: toolCall.function.name,
      input: parseArguments(toolCall.function.arguments),
    });
  }
  return blocks;
}

/**
 * Returns a tool message as a `tool_result` block. Throws a `TypeError` if
 * the message has no `tool_call_id`.
 */
function toolResultBlock(message: Message): Anthropic.ToolResultBlockParam {
  if (!message.tool_call_id) {
    throw new TypeError('A tool message needs the tool_call_id it answers.');
  }
  return {
    type: 'tool_result',
    tool_use_id: message.tool_call_id,
    content: contentText(message.content),
  };
}

/** Returns message content as a list of content blocks. */
function asBlocks(
  content: string | Anthropic.ContentBlockParam[],
): Anthropic.ContentBlockParam[] {
  if (typeof content === 'string') {
    return content ? [{type: 'text', text: content}] : [];
  }
  return content;
}

/**
 * Returns an OpenAI function tool in the Anthropic format. Tools of other
 * types are taken to be in the Anthropic format already, such as Anthropic's
 * server tools, and pass through.
 */
function anthropicTool(tool: ChatCompletionTool): unknown {
  if (tool.type !== 'function') {
    return tool;
  }
  const {name, description, parameters} = tool.function;
  const hasParameters =
    parameters !== undefined && Object.keys(parameters).length > 0;
  return {
    name,
    input_schema: hasParameters ? parameters : {type: 'object', properties: {}},
    ...(description ? {description} : {}),
  };
}

/**
 * Returns an OpenAI `tool_choice` in the Anthropic format. A `tool_choice`
 * that is neither a string nor a function is taken to be in the Anthropic
 * format already. Throws a `TypeError` for a string other than `auto`,
 * `required`, and `none`.
 */
function anthropicToolChoice(toolChoice: ToolChoice): {
  type: unknown;
  [field: string]: unknown;
} {
  if (typeof toolChoice === 'string') {
    const type = TOOL_CHOICES.get(toolChoice);
    if (type === undefined) {
      throw new TypeError(
        `Unsupported tool_choice ${JSON.stringify(toolChoice)}; expected ` +
          '"auto", "required", "none", or a function.',
      );
    }
    return {type};
  }
  if (toolChoice.type === 'function') {
    return {type: 'tool', name: toolChoice.function.name};
  }
  return {...(toolChoice as {type: unknown})};
}

/**
 * Returns an OpenAI `response_format` as an Anthropic output format, or
 * undefined for a `text` one, which is the default. Throws a `TypeError` for
 * a format that is neither `text` nor `json_schema` with a schema that
 * Anthropic can take.
 */
function outputFormat(
  responseFormat: ResponseFormat,
): {type: 'json_schema'; schema: Record<string, unknown>} | undefined {
  if (responseFormat.type === 'text') {
    return undefined;
  }
  if (responseFormat.type !== 'json_schema') {
    throw new TypeError(
      `Unsupported response_format type ${JSON.stringify(responseFormat.type)} ` +
        'for Anthropic; expected "text" or "json_schema".',
    );
  }
  const schema = responseFormat.json_schema?.schema;
  if (schema == null) {
    throw new TypeError(
      'A json_schema response_format needs a schema for Anthropic.',
    );
  }
  try {
    return {type: 'json_schema', schema: transformJSONSchema(schema)};
  } catch (error) {
    throw new TypeError(
      'Cannot convert the response_format schema for Anthropic: ' +
        errorMessage(error),
      {cause: error},
    );
  }
}

/** Returns an Anthropic stop reason as an OpenAI finish reason. */
function finishReason(stopReason: string | null): string | null {
  if (stopReason === null) {
    return null;
  }
  return FINISH_REASONS.get(stopReason) ?? 'stop';
}

/**
 * Returns Anthropic token usage in the canonical form.
 *
 * Anthropic counts the prompt tokens read from or written to the cache apart
 * from `input_tokens`; the prompt tokens add them up, as OpenAI counts them.
 *
 * @param usages The usages that report the counts, most recent first, such as
 *     a stream's `message_delta` usage and then its `message_start` usage.
 *     Each count comes from the first usage that reports it.
 */
function completionUsage(
  ...usages: ReadonlyArray<AnthropicUsage | undefined>
): CompletionUsage {
  const tokenCount = (
    count: (usage: AnthropicUsage) => number | null | undefined,
  ): number => {
    for (const usage of usages) {
      const value = usage === undefined ? undefined : count(usage);
      if (value != null) {
        return value;
      }
    }
    return 0;
  };
  const inputTokens = tokenCount((usage) => usage.input_tokens);
  const cacheReadTokens = tokenCount((usage) => usage.cache_read_input_tokens);
  const cacheCreationTokens = tokenCount(
    (usage) => usage.cache_creation_input_tokens,
  );
  const outputTokens = tokenCount((usage) => usage.output_tokens);
  const thinkingTokens = tokenCount(
    (usage) => usage.output_tokens_details?.thinking_tokens,
  );
  const promptTokens = inputTokens + cacheReadTokens + cacheCreationTokens;
  const usage: CompletionUsage = {
    prompt_tokens: promptTokens,
    completion_tokens: outputTokens,
    total_tokens: promptTokens + outputTokens,
    prompt_tokens_details: {cached_tokens: cacheReadTokens},
  };
  if (thinkingTokens) {
    usage.completion_tokens_details = {reasoning_tokens: thinkingTokens};
  }
  return usage;
}

/**
 * Converts one stream event into a canonical chunk, updating the state of the
 * stream.
 *
 * @return The chunk, or undefined for an event without anything to report,
 *     such as a ping or the end of a content block.
 */
function convertStreamEvent(
  event: Anthropic.RawMessageStreamEvent,
  state: StreamState,
): ChatCompletionChunk | undefined {
  switch (event.type) {
    case 'message_start':
      state.id = event.message.id;
      state.model = event.message.model;
      state.created = unixTime();
      state.startUsage = event.message.usage;
      return chunk(state, {role: 'assistant'});
    case 'content_block_start':
      return convertBlockStart(event, state);
    case 'content_block_delta':
      return convertBlockDelta(event, state);
    case 'message_delta':
      return chunk(
        state,
        {},
        finishReason(event.delta.stop_reason),
        completionUsage(event.usage, state.startUsage),
      );
    default:
      return undefined;
  }
}

/** Converts a `content_block_start` event into a canonical chunk. */
function convertBlockStart(
  event: StreamEvent<'content_block_start'>,
  state: StreamState,
): ChatCompletionChunk | undefined {
  const block = event.content_block;
  if (block.type === 'tool_use') {
    const index = state.toolCallIndexes.size;
    state.toolCallIndexes.set(event.index, index);
    return chunk(state, {
      tool_calls: [
        {
          index,
          id: block.id,
          type: 'function',
          function: {name: block.name, arguments: ''},
        },
      ],
    });
  }
  if (block.type === 'text' && block.text) {
    return chunk(state, {content: block.text});
  }
  return undefined;
}

/** Converts a `content_block_delta` event into a canonical chunk. */
function convertBlockDelta(
  event: StreamEvent<'content_block_delta'>,
  state: StreamState,
): ChatCompletionChunk | undefined {
  const {delta} = event;
  if (delta.type === 'text_delta' && delta.text) {
    return chunk(state, {content: delta.text});
  }
  if (delta.type === 'thinking_delta' && delta.thinking) {
    return chunk(state, {reasoning_content: delta.thinking});
  }
  if (delta.type === 'input_json_delta' && delta.partial_json) {
    const index = state.toolCallIndexes.get(event.index);
    if (index === undefined) {
      return undefined;
    }
    return chunk(state, {
      tool_calls: [{index, function: {arguments: delta.partial_json}}],
    });
  }
  return undefined;
}

/** Returns a single-choice chunk of the stream that `state` describes. */
function chunk(
  state: StreamState,
  delta: ChoiceDelta,
  finishReason: string | null = null,
  usage?: CompletionUsage,
): ChatCompletionChunk {
  const result: ChatCompletionChunk = {
    id: state.id,
    object: 'chat.completion.chunk',
    created: state.created,
    model: state.model,
    choices: [{index: 0, delta, finish_reason: finishReason}],
  };
  if (usage !== undefined) {
    result.usage = usage;
  }
  return result;
}

/** Returns the current time in Unix seconds. */
function unixTime(): number {
  return Math.floor(Date.now() / 1000);
}
