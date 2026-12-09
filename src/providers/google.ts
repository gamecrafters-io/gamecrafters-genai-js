/**
 * @fileoverview The Google provider: the Gemini API, through the
 * `@google/genai` SDK.
 *
 * `GoogleMessageConverter` converts the OpenAI-format conversation into Gemini
 * contents, and the API's responses and stream chunks back:
 *
 * - System and developer messages become the `systemInstruction`.
 * - Assistant messages become `model` contents and tool messages
 *   `functionResponse` parts. Consecutive contents of one role merge, since
 *   Gemini expects `user` and `model` turns to alternate, so the results of
 *   parallel tool calls share one content.
 * - Function calls without an ID get `call_<n>` IDs, and a tool message's
 *   `tool_call_id` leads back to the function name its response needs.
 * - The thought signature of a function call travels in the tool call's
 *   `extra_content` as `{google: {thought_signature: '<base64>'}}` and goes
 *   back with the call: Gemini 3 models reject the function calls of the
 *   current turn without their signatures.
 * - Tool parameter schemas lose the JSON Schema keywords outside Gemini's
 *   schema subset, such as `additionalProperties` and `$schema`.
 * - A `json_object` or `json_schema` `response_format` asks for JSON with the
 *   `application/json` response media type, and the schema of a `json_schema`
 *   one becomes the response JSON schema, which takes JSON Schema as it is.
 *
 * ```ts
 * const client = new Client({google: {apiKey: googleApiKey}});
 * const response = await client.chat.completions.create({
 *   model: 'google/gemini-flash-latest',
 *   messages: [{role: 'user', content: 'Hello!'}],
 * });
 * ```
 *
 * Without a `baseURL` or an `apiKey`, the provider reads them from the
 * `GOOGLE_BASE_URL` and `GOOGLE_API_KEY` environment variables.
 * `max_tokens` becomes `maxOutputTokens` and `stop` becomes `stopSequences`;
 * other parameters pass through as fields of
 * `GenerateContentConfig`, with snake_case names, as in the OpenAI format,
 * becoming camelCase, so `top_p` becomes `topP`. The SDK sends only the fields
 * that `GenerateContentConfig` defines, so it leaves out parameters that
 * Gemini lacks, such as `parallel_tool_calls`.
 */

import {
  FunctionCallingConfigMode,
  GoogleGenAI,
  type Candidate,
  type Content,
  type FunctionCallingConfig,
  type FunctionDeclaration,
  type GenerateContentConfig,
  type GenerateContentParameters,
  type GenerateContentResponse,
  type GenerateContentResponseUsageMetadata,
  type GoogleGenAIOptions,
  type Part,
  type Schema,
  type Tool,
} from '@google/genai';
import {GenAIError, clientCreationError, requestError} from '../errors.js';
import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionMessage,
  ChatCompletionMessageToolCall,
  ChatCompletionTool,
  Choice,
  ChoiceDelta,
  CompletionUsage,
  FunctionDefinition,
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
} from '../framework/converter.js';
import {Provider} from '../provider.js';

/** The name of the provider in error messages. */
const PROVIDER_NAME = 'Google';
/** The key of the provider, as in `<provider>/<model>` models. */
const PROVIDER_KEY = 'google';
const SYSTEM_ROLES: ReadonlySet<Role> = new Set(['system', 'developer']);
/** The keywords of the OpenAPI schema subset that function declarations take. */
const SCHEMA_KEYS: ReadonlySet<string> = new Set([
  'anyOf',
  'default',
  'description',
  'enum',
  'example',
  'format',
  'items',
  'maxItems',
  'maxLength',
  'maxProperties',
  'maximum',
  'minItems',
  'minLength',
  'minProperties',
  'minimum',
  'nullable',
  'pattern',
  'properties',
  'propertyOrdering',
  'required',
  'title',
  'type',
]);
const FINISH_REASONS: ReadonlyMap<string, string> = new Map([
  ['STOP', 'stop'],
  ['MAX_TOKENS', 'length'],
  ['SAFETY', 'content_filter'],
  ['RECITATION', 'content_filter'],
  ['BLOCKLIST', 'content_filter'],
  ['PROHIBITED_CONTENT', 'content_filter'],
  ['SPII', 'content_filter'],
  ['IMAGE_SAFETY', 'content_filter'],
]);
const FUNCTION_CALLING_MODES: ReadonlyMap<string, FunctionCallingConfigMode> =
  new Map([
    ['auto', FunctionCallingConfigMode.AUTO],
    ['required', FunctionCallingConfigMode.ANY],
    ['none', FunctionCallingConfigMode.NONE],
  ]);
/** The media types of the image file extensions that Gemini can take. */
const IMAGE_MEDIA_TYPES: ReadonlyMap<string, string> = new Map([
  ['avif', 'image/avif'],
  ['bmp', 'image/bmp'],
  ['gif', 'image/gif'],
  ['heic', 'image/heic'],
  ['heif', 'image/heif'],
  ['jpeg', 'image/jpeg'],
  ['jpg', 'image/jpeg'],
  ['png', 'image/png'],
  ['svg', 'image/svg+xml'],
  ['tif', 'image/tiff'],
  ['tiff', 'image/tiff'],
  ['webp', 'image/webp'],
]);

/**
 * The configuration of a Google provider: a `baseURL`, and the options of the
 * SDK client, such as `apiKey` and `httpOptions`.
 */
export interface GoogleProviderConfig extends GoogleGenAIOptions {
  /**
   * The base URL of the API, such as a proxy's, in place of
   * `https://generativelanguage.googleapis.com`. It becomes the `baseUrl` of
   * `httpOptions`, over any base URL there. Without it, the `baseUrl` of
   * `httpOptions` or else the `GOOGLE_BASE_URL` environment variable applies.
   */
  baseURL?: string | null;
}

/** The system instruction and the contents of a Gemini request. */
export interface GoogleRequestContents {
  /**
   * The texts of the system and developer messages, or undefined without
   * them.
   */
  systemInstruction: string | undefined;
  /** The other messages, as Gemini contents. */
  contents: Content[];
}

/** What one Gemini stream has reported so far. */
interface StreamState {
  /** The model of the request, until a chunk names its version. */
  model: string;
  /** When the stream started, in Unix seconds. */
  created: number;
  /** The response ID, from the first chunk that has one. */
  id: string;
  /** Whether a chunk with the assistant role was produced. */
  started: boolean;
  /** The number of function calls so far. */
  toolCallCount: number;
  /** The finish reason, once a chunk reports it. */
  finishReason: string | undefined;
  /** The latest token usage that a chunk reported. */
  usageMetadata: GenerateContentResponseUsageMetadata | undefined;
}

/** The texts, thoughts, and function calls of a candidate. */
interface CandidateParts {
  /** The texts of the answer. */
  texts: string[];
  /** The texts of the thoughts. */
  thoughts: string[];
  /** The function calls, as tool calls in the OpenAI format. */
  toolCalls: ChatCompletionMessageToolCall[];
}

/** Converts between canonical messages and Gemini contents. */
export class GoogleMessageConverter {
  /**
   * Converts messages into a system instruction and Gemini contents. Throws a
   * `TypeError` if a message has content or tool call arguments that Gemini
   * cannot take.
   *
   * @param messages The conversation, which is not modified.
   * @return The system instruction and the other messages as contents.
   */
  convertRequest(messages: readonly Message[]): GoogleRequestContents {
    const systemTexts: string[] = [];
    const contents: Array<Content & {parts: Part[]}> = [];
    const functionNames = new Map<string, string>();
    for (const message of messages) {
      if (SYSTEM_ROLES.has(message.role)) {
        const text = contentText(message.content);
        if (text) {
          systemTexts.push(text);
        }
        continue;
      }
      let content: Content & {parts: Part[]};
      if (message.role === 'assistant') {
        content = {role: 'model', parts: modelParts(message, functionNames)};
      } else if (message.role === 'tool') {
        content = {
          role: 'user',
          parts: [functionResponsePart(message, functionNames)],
        };
      } else {
        content = {role: 'user', parts: userParts(message.content)};
      }
      if (content.parts.length === 0) {
        continue;
      }
      const previous = contents.at(-1);
      if (previous !== undefined && previous.role === content.role) {
        previous.parts.push(...content.parts);
      } else {
        contents.push(content);
      }
    }
    return {
      systemInstruction: systemTexts.join('\n\n') || undefined,
      contents,
    };
  }

  /**
   * Converts OpenAI request parameters into a generation config.
   *
   * `max_completion_tokens` and `max_tokens` become `maxOutputTokens`, `stop`
   * becomes `stopSequences`, `tools` and `tool_choice` take the Gemini format,
   * and `response_format` becomes `responseMimeType` and
   * `responseJsonSchema`, unless the parameters give them. Parameters that
   * are null are left out, and the others pass through as fields of
   * `GenerateContentConfig`, such as `temperature` or `thinkingConfig`, with
   * snake_case names becoming camelCase; the SDK leaves out the fields that
   * `GenerateContentConfig` does not define. Throws a `TypeError` if
   * `tool_choice` or `response_format` has an unsupported value.
   *
   * @param params The request parameters in the OpenAI format.
   * @return A new generation config.
   */
  convertParameters(params: ProviderRequestParams): GenerateContentConfig {
    const {
      max_completion_tokens: maxCompletionTokens,
      max_tokens: maxTokens,
      stop,
      tools,
      tool_choice: toolChoice,
      response_format: responseFormat,
      ...others
    } = params;
    const config: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(others)) {
      if (value != null) {
        config[camelCase(key)] = value;
      }
    }
    const maxOutputTokens = maxCompletionTokens ?? maxTokens;
    if (maxOutputTokens != null) {
      config.maxOutputTokens ??= maxOutputTokens;
    }
    if (stop != null) {
      config.stopSequences = typeof stop === 'string' ? [stop] : [...stop];
    }
    if (tools?.length) {
      config.tools = geminiTools(tools);
    }
    if (toolChoice != null) {
      config.toolConfig = {
        functionCallingConfig: functionCallingConfig(toolChoice),
      };
    }
    if (responseFormat != null) {
      for (const [key, value] of Object.entries(
        responseConfig(responseFormat),
      )) {
        config[key] ??= value;
      }
    }
    // The other parameters pass through as they are, for the API to check.
    return config;
  }

  /**
   * Converts a Gemini response into a canonical completion.
   *
   * @param response The response of `generateContent`.
   * @param model The model of the request, for a response without a model
   *     version.
   * @return The completion, with one choice per candidate. A response without
   *     candidates, such as for a blocked prompt, gets one empty choice.
   */
  convertResponse(
    response: GenerateContentResponse,
    model: string,
  ): ChatCompletion {
    let choices = (response.candidates ?? []).map(choice);
    if (choices.length === 0) {
      const blocked = response.promptFeedback?.blockReason !== undefined;
      choices = [
        {
          index: 0,
          message: {role: 'assistant', content: null},
          finish_reason: blocked ? 'content_filter' : null,
        },
      ];
    }
    const createTime = Date.parse(response.createTime ?? '');
    const completion: ChatCompletion = {
      id: response.responseId ?? '',
      object: 'chat.completion',
      created: Number.isNaN(createTime)
        ? unixTime()
        : Math.floor(createTime / 1000),
      model: response.modelVersion || model,
      choices,
    };
    const usage = completionUsage(response.usageMetadata);
    if (usage !== undefined) {
      completion.usage = usage;
    }
    return completion;
  }

  /**
   * Converts the chunks of a Gemini stream into canonical chunks.
   *
   * The finish reason and the token usage come in a last chunk of their own,
   * once the Gemini stream ends.
   *
   * @param responses The chunks that `generateContentStream` streamed.
   * @param model The model of the request, until a chunk names its version.
   * @return The chunks with text or function calls, and then the last chunk.
   */
  async *convertStream(
    responses: AsyncIterable<GenerateContentResponse>,
    model: string,
  ): AsyncGenerator<ChatCompletionChunk> {
    const state: StreamState = {
      model,
      created: unixTime(),
      id: '',
      started: false,
      toolCallCount: 0,
      finishReason: undefined,
      usageMetadata: undefined,
    };
    for await (const response of responses) {
      const chunk = convertStreamChunk(response, state);
      if (chunk !== undefined) {
        yield chunk;
      }
    }
    yield streamChunk(
      state,
      state.started ? {} : {role: 'assistant'},
      finishReason(state.finishReason, state.toolCallCount > 0),
      completionUsage(state.usageMetadata),
    );
  }
}

/** Chat completions through the Gemini Developer API. */
export class GoogleProvider extends Provider {
  /** The SDK client. */
  readonly client: GoogleGenAI;
  /** The converter between canonical messages and Gemini contents. */
  readonly converter = new GoogleMessageConverter();

  /**
   * Creates the SDK client. Throws a `GenAIError` if the SDK rejects the
   * configuration, or if no API key is set for the Gemini Developer API.
   */
  constructor(config: GoogleProviderConfig = {}) {
    super();
    const {baseURL, ...clientOptions} = config;
    let baseUrl = baseURL;
    if (baseUrl == null && !clientOptions.httpOptions?.baseUrl) {
      baseUrl = process.env.GOOGLE_BASE_URL || undefined;
    }
    if (baseUrl != null) {
      clientOptions.httpOptions = {...clientOptions.httpOptions, baseUrl};
    }
    try {
      this.client = new GoogleGenAI(clientOptions);
    } catch (error) {
      throw clientCreationError(PROVIDER_NAME, PROVIDER_KEY, error);
    }
    // Without a key, the SDK would look for Google Cloud credentials instead,
    // and fail only once a request needs them.
    const apiKey =
      config.apiKey || process.env.GOOGLE_API_KEY || process.env.GEMINI_API_KEY;
    if (!this.client.vertexai && !apiKey) {
      throw new GenAIError(
        'No Google API key: set apiKey in the provider config or the ' +
          'GOOGLE_API_KEY environment variable.',
        {provider: PROVIDER_KEY},
      );
    }
  }

  override async chatCompletionsCreate(
    model: string,
    messages: readonly Message[],
    params: ProviderRequestParams = {},
    options?: RequestOptions,
  ): Promise<ChatCompletion> {
    const request = this.request(model, messages, params, options);
    let response: GenerateContentResponse;
    try {
      response = await this.client.models.generateContent(request);
    } catch (error) {
      // The SDK throws an `ApiError` for an error response, and the error of
      // the underlying request otherwise, such as a network failure or an
      // aborted request, so every error of a request becomes a `GenAIError`.
      throw requestError(PROVIDER_NAME, PROVIDER_KEY, error);
    }
    return this.converter.convertResponse(response, model);
  }

  override async *chatCompletionsCreateStream(
    model: string,
    messages: readonly Message[],
    params: ProviderRequestParams = {},
    options?: RequestOptions,
  ): AsyncGenerator<ChatCompletionChunk> {
    const request = this.request(model, messages, params, options);
    let responses: AsyncGenerator<GenerateContentResponse>;
    try {
      responses = await this.client.models.generateContentStream(request);
    } catch (error) {
      throw requestError(PROVIDER_NAME, PROVIDER_KEY, error);
    }
    yield* this.converter.convertStream(withRequestErrors(responses), model);
  }

  /** Returns the parameters of `generateContent` for a request. */
  private request(
    model: string,
    messages: readonly Message[],
    params: ProviderRequestParams,
    options: RequestOptions = {},
  ): GenerateContentParameters {
    const {systemInstruction, contents} =
      this.converter.convertRequest(messages);
    const config = this.converter.convertParameters(params);
    if (systemInstruction !== undefined) {
      config.systemInstruction = systemInstruction;
    }
    if (options.signal !== undefined) {
      config.abortSignal = options.signal;
    }
    if (options.timeout !== undefined) {
      config.httpOptions = {...config.httpOptions, timeout: options.timeout};
    }
    if (options.headers !== undefined) {
      config.httpOptions = {
        ...config.httpOptions,
        headers: {...config.httpOptions?.headers, ...options.headers},
      };
    }
    return {model, contents, config};
  }
}

/**
 * Returns user content as Gemini parts. Throws a `TypeError` for a part that
 * is not a text part or an image that Gemini can take.
 */
function userParts(content: Message['content']): Part[] {
  if (!content) {
    return [];
  }
  if (typeof content === 'string') {
    return [{text: content}];
  }
  return content.flatMap((part): Part[] => {
    if (part.type === 'text') {
      return part.text ? [{text: part.text}] : [];
    }
    if (part.type === 'image_url') {
      return [imagePart(part.image_url.url)];
    }
    // Callers may send part types that the canonical types do not know.
    const {type} = part as {type: unknown};
    throw new TypeError(
      `Unsupported content part type for Google: ${JSON.stringify(type)}.`,
    );
  });
}

/**
 * Returns the URL of an `image_url` part as a Gemini part.
 *
 * A base64 data URL becomes inline data. Gemini fetches other URLs itself, and
 * needs their media type, which comes from the file extension. Throws a
 * `TypeError` for a URL that is not a data URL and has no known image file
 * extension.
 */
function imagePart(url: string): Part {
  const dataUrl = parseDataUrl(url);
  if (dataUrl !== undefined) {
    return {inlineData: {mimeType: dataUrl.mediaType, data: dataUrl.data}};
  }
  const extension = /\.([^./]+)$/.exec(URL.parse(url)?.pathname ?? '')?.[1];
  const mimeType = IMAGE_MEDIA_TYPES.get(extension?.toLowerCase() ?? '');
  if (mimeType === undefined) {
    throw new TypeError(
      'Cannot tell the media type of the image URL ' +
        `${JSON.stringify(url.slice(0, 80))} for Google: use a base64 data ` +
        'URL or a URL with an image file extension.',
    );
  }
  return {fileData: {fileUri: url, mimeType}};
}

/**
 * Returns an assistant message as Gemini parts.
 *
 * @param message The assistant message.
 * @param functionNames The function names by tool call ID, to which this
 *     function adds the message's tool calls.
 */
function modelParts(
  message: Message,
  functionNames: Map<string, string>,
): Part[] {
  const parts: Part[] = [];
  const text = contentText(message.content);
  if (text) {
    parts.push({text});
  }
  for (const toolCall of message.tool_calls ?? []) {
    const {name, arguments: args} = toolCall.function;
    functionNames.set(toolCall.id, name);
    const part: Part = {functionCall: {name, args: parseArguments(args)}};
    const google = toolCall.extra_content?.google;
    const signature = isRecord(google) ? google.thought_signature : undefined;
    if (typeof signature === 'string' && signature) {
      part.thoughtSignature = signature;
    }
    parts.push(part);
  }
  return parts;
}

/**
 * Returns a tool message as a `functionResponse` part. The function name comes
 * from the tool call that the message answers, or else from the message's
 * `name`. Throws a `TypeError` if the message has no `tool_call_id`.
 */
function functionResponsePart(
  message: Message,
  functionNames: ReadonlyMap<string, string>,
): Part {
  const toolCallId = message.tool_call_id;
  if (!toolCallId) {
    throw new TypeError('A tool message needs the tool_call_id it answers.');
  }
  const name = functionNames.get(toolCallId) || message.name || toolCallId;
  return {
    functionResponse: {name, response: functionResponse(message.content)},
  };
}

/**
 * Returns a tool result as the JSON object a function response takes. A JSON
 * object passes as it is; any other result becomes the `output`, the key
 * Gemini reads a function's output from.
 */
function functionResponse(
  content: Message['content'],
): Record<string, unknown> {
  const text = contentText(content);
  let result: unknown;
  try {
    result = JSON.parse(text);
  } catch {
    return {output: text};
  }
  return isRecord(result) ? result : {output: result};
}

/**
 * Returns OpenAI tools as Gemini tools. Function tools become the
 * declarations of one Gemini tool. Tools of other types are taken to be in
 * the Gemini format already, such as `{googleSearch: {}}`, and pass through.
 */
function geminiTools(tools: readonly ChatCompletionTool[]): Tool[] {
  const declarations: FunctionDeclaration[] = [];
  const otherTools: Tool[] = [];
  for (const tool of tools) {
    if (tool.type === 'function') {
      declarations.push(functionDeclaration(tool.function));
    } else {
      // The canonical types know only function tools.
      otherTools.push(tool as unknown as Tool);
    }
  }
  if (declarations.length === 0) {
    return otherTools;
  }
  return [{functionDeclarations: declarations}, ...otherTools];
}

/** Returns an OpenAI function definition as a function declaration. */
function functionDeclaration(
  definition: FunctionDefinition,
): FunctionDeclaration {
  const declaration: FunctionDeclaration = {name: definition.name};
  if (definition.description) {
    declaration.description = definition.description;
  }
  const {parameters} = definition;
  // A function without parameters has no schema: Gemini rejects an object
  // schema without properties.
  if (
    isRecord(parameters?.properties) &&
    Object.keys(parameters.properties).length > 0
  ) {
    // The pruned schema passes through as it is, for the API to check.
    declaration.parameters = pruneSchema(parameters) as Schema;
  }
  return declaration;
}

/** Returns a JSON schema without the keywords Gemini does not accept. */
function pruneSchema(schema: unknown): unknown {
  if (!isRecord(schema)) {
    return schema;
  }
  const pruned: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(schema)) {
    if (!SCHEMA_KEYS.has(key)) {
      continue;
    }
    if (key === 'properties' && isRecord(value)) {
      pruned[key] = Object.fromEntries(
        Object.entries(value).map(([name, item]) => [name, pruneSchema(item)]),
      );
    } else if (key === 'items') {
      pruned[key] = pruneSchema(value);
    } else if (key === 'anyOf' && Array.isArray(value)) {
      pruned[key] = value.map(pruneSchema);
    } else {
      pruned[key] = value;
    }
  }
  return pruned;
}

/**
 * Returns an OpenAI `tool_choice` as a function calling config. Throws a
 * `TypeError` if `toolChoice` is not `auto`, `required`, `none`, or a
 * function.
 */
function functionCallingConfig(toolChoice: ToolChoice): FunctionCallingConfig {
  if (typeof toolChoice === 'string') {
    const mode = FUNCTION_CALLING_MODES.get(toolChoice);
    if (mode !== undefined) {
      return {mode};
    }
  } else if (toolChoice.type === 'function') {
    return {
      mode: FunctionCallingConfigMode.ANY,
      allowedFunctionNames: [toolChoice.function.name],
    };
  }
  throw new TypeError(
    `Unsupported tool_choice ${JSON.stringify(toolChoice)}; expected ` +
      '"auto", "required", "none", or a function.',
  );
}

/**
 * Returns the generation config fields of an OpenAI `response_format`: the
 * JSON media type for a `json_object` or `json_schema` format, with the
 * schema of a `json_schema` one as the response JSON schema, and no fields
 * for a `text` one, which is the default. Throws a `TypeError` for a format
 * of another type.
 */
function responseConfig(
  responseFormat: ResponseFormat,
): Pick<GenerateContentConfig, 'responseMimeType' | 'responseJsonSchema'> {
  switch (responseFormat.type) {
    case 'text':
      return {};
    case 'json_object':
      return {responseMimeType: 'application/json'};
    case 'json_schema': {
      const schema = responseFormat.json_schema?.schema;
      return {
        responseMimeType: 'application/json',
        ...(schema == null ? {} : {responseJsonSchema: schema}),
      };
    }
    default:
      throw new TypeError(
        'Unsupported response_format type ' +
          `${JSON.stringify((responseFormat as {type: unknown}).type)} for ` +
          'Google; expected "text", "json_object", or "json_schema".',
      );
  }
}

/** Returns a Gemini candidate as a canonical choice. */
function choice(candidate: Candidate, position: number): Choice {
  const {texts, thoughts, toolCalls} = splitParts(candidate, 0);
  const message: ChatCompletionMessage = {
    role: 'assistant',
    content: texts.join('') || null,
  };
  if (thoughts.length > 0) {
    message.reasoning_content = thoughts.join('');
  }
  if (toolCalls.length > 0) {
    message.tool_calls = toolCalls;
  }
  return {
    index: candidate.index ?? position,
    message,
    finish_reason: finishReason(candidate.finishReason, toolCalls.length > 0),
  };
}

/**
 * Splits the parts of a candidate into texts, thoughts, and tool calls.
 *
 * @param candidate A candidate of a response or of a stream chunk.
 * @param firstCallIndex The index of the candidate's first function call in
 *     the message, which synthesized tool call IDs count from.
 */
function splitParts(
  candidate: Candidate,
  firstCallIndex: number,
): CandidateParts {
  const parts: CandidateParts = {texts: [], thoughts: [], toolCalls: []};
  for (const part of candidate.content?.parts ?? []) {
    if (part.functionCall) {
      parts.toolCalls.push(
        toolCall(part, firstCallIndex + parts.toolCalls.length),
      );
    } else if (part.text) {
      (part.thought ? parts.thoughts : parts.texts).push(part.text);
    }
  }
  return parts;
}

/**
 * Returns a function call part as a tool call in the OpenAI format.
 *
 * @param part The part with the function call.
 * @param index The index of the call in its message, for the `call_<n>` ID of
 *     a function call without an ID.
 */
function toolCall(part: Part, index: number): ChatCompletionMessageToolCall {
  const functionCall = part.functionCall ?? {};
  const converted: ChatCompletionMessageToolCall = {
    id: functionCall.id || `call_${index}`,
    type: 'function',
    function: {
      name: functionCall.name ?? '',
      arguments: JSON.stringify(functionCall.args ?? {}),
    },
  };
  if (part.thoughtSignature) {
    converted.extra_content = {
      google: {thought_signature: part.thoughtSignature},
    };
  }
  return converted;
}

/**
 * Returns a Gemini finish reason as an OpenAI finish reason. Gemini has no
 * finish reason for function calls, so a message with tool calls finishes with
 * `tool_calls`.
 */
function finishReason(
  reason: string | undefined,
  hasToolCalls: boolean,
): string | null {
  if (hasToolCalls) {
    return 'tool_calls';
  }
  if (reason === undefined) {
    return null;
  }
  return FINISH_REASONS.get(reason) ?? reason.toLowerCase();
}

/**
 * Returns Gemini usage metadata in the canonical form.
 *
 * Gemini counts the thought tokens apart from the candidate tokens, and the
 * prompt tokens of tool results apart from the prompt; the canonical counts
 * add them up, as OpenAI counts them.
 */
function completionUsage(
  metadata: GenerateContentResponseUsageMetadata | undefined,
): CompletionUsage | undefined {
  if (metadata === undefined) {
    return undefined;
  }
  const promptTokens =
    (metadata.promptTokenCount ?? 0) + (metadata.toolUsePromptTokenCount ?? 0);
  const thoughtsTokens = metadata.thoughtsTokenCount ?? 0;
  const completionTokens =
    (metadata.candidatesTokenCount ?? 0) + thoughtsTokens;
  const usage: CompletionUsage = {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: metadata.totalTokenCount ?? promptTokens + completionTokens,
    prompt_tokens_details: {
      cached_tokens: metadata.cachedContentTokenCount ?? 0,
    },
  };
  if (thoughtsTokens) {
    usage.completion_tokens_details = {reasoning_tokens: thoughtsTokens};
  }
  return usage;
}

/**
 * Converts one chunk of a Gemini stream into a canonical chunk, updating the
 * state of the stream. The finish reason and the token usage wait for the
 * last chunk.
 *
 * @return The chunk, or undefined for a Gemini chunk without text or function
 *     calls.
 */
function convertStreamChunk(
  response: GenerateContentResponse,
  state: StreamState,
): ChatCompletionChunk | undefined {
  state.id ||= response.responseId ?? '';
  state.model = response.modelVersion || state.model;
  if (response.usageMetadata !== undefined) {
    state.usageMetadata = response.usageMetadata;
  }
  const candidate = response.candidates?.[0];
  if (candidate === undefined) {
    return undefined;
  }
  if (candidate.finishReason !== undefined) {
    state.finishReason = candidate.finishReason;
  }
  const {texts, thoughts, toolCalls} = splitParts(
    candidate,
    state.toolCallCount,
  );
  if (texts.length + thoughts.length + toolCalls.length === 0) {
    return undefined;
  }
  const delta: ChoiceDelta = state.started ? {} : {role: 'assistant'};
  if (texts.length > 0) {
    delta.content = texts.join('');
  }
  if (thoughts.length > 0) {
    delta.reasoning_content = thoughts.join('');
  }
  if (toolCalls.length > 0) {
    delta.tool_calls = toolCalls.map((call, position) => ({
      index: state.toolCallCount + position,
      ...call,
    }));
  }
  state.started = true;
  state.toolCallCount += toolCalls.length;
  return streamChunk(state, delta);
}

/** Returns a single-choice chunk of the stream that `state` describes. */
function streamChunk(
  state: StreamState,
  delta: ChoiceDelta,
  finishReason: string | null = null,
  usage?: CompletionUsage,
): ChatCompletionChunk {
  const chunk: ChatCompletionChunk = {
    id: state.id,
    object: 'chat.completion.chunk',
    created: state.created,
    model: state.model,
    choices: [{index: 0, delta, finish_reason: finishReason}],
  };
  if (usage !== undefined) {
    chunk.usage = usage;
  }
  return chunk;
}

/** Yields the chunks of a stream, throwing its errors as `GenAIError`s. */
async function* withRequestErrors(
  responses: AsyncIterable<GenerateContentResponse>,
): AsyncGenerator<GenerateContentResponse> {
  try {
    yield* responses;
  } catch (error) {
    throw requestError(PROVIDER_NAME, PROVIDER_KEY, error);
  }
}

/** Returns snake_case names in camelCase, and other names as they are. */
function camelCase(name: string): string {
  return name.replace(/_([a-z\d])/g, (_match, letter: string) =>
    letter.toUpperCase(),
  );
}

/** Returns the current time in Unix seconds. */
function unixTime(): number {
  return Math.floor(Date.now() / 1000);
}
