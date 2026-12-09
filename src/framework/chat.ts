/**
 * @fileoverview Canonical chat completion types shared by every provider.
 *
 * The types follow the OpenAI Chat Completions wire format. Each provider
 * adapter converts its SDK's responses into `ChatCompletion` and its stream
 * events into `ChatCompletionChunk`, so callers read the output of every
 * provider the same way, for example as `response.choices[0].message.content`.
 *
 * Two fields extend the wire format for the automatic tool loop:
 * `ChatCompletion.intermediate_responses` holds the responses of the earlier
 * turns, and `Choice.intermediate_messages` holds the messages exchanged on the
 * way to the final answer.
 */

/** The author of a message. */
export type Role = 'developer' | 'system' | 'user' | 'assistant' | 'tool';

/** A function call requested by the model. */
export interface FunctionCall {
  /** The name of the function to call. */
  name: string;
  /**
   * The arguments as a JSON-encoded object. Models can produce invalid JSON or
   * parameters the function does not define, so validate them before calling
   * the function.
   */
  arguments: string;
}

/** A tool call in an assistant message. */
export interface ChatCompletionMessageToolCall {
  /** The ID that the tool message answering this call refers to. */
  id: string;
  /** The type of the tool; only functions are supported. */
  type: 'function';
  /** The function the model asked to call. */
  function: FunctionCall;
  /**
   * Provider data that must go back with the call in later requests, by
   * provider, such as Google's thought signature as
   * `{google: {thought_signature: '<base64>'}}`.
   */
  extra_content?: Record<string, unknown> | null;
}

/** A text part of a message's content. */
export interface TextContentPart {
  type: 'text';
  /** The text. */
  text: string;
}

/** An image part of a user message's content. */
export interface ImageUrlContentPart {
  type: 'image_url';
  image_url: {
    /** An HTTP or HTTPS URL of the image, or a base64 `data:` URL. */
    url: string;
    /** How closely OpenAI models look at the image. */
    detail?: 'auto' | 'low' | 'high';
  };
}

/** A part of a multimodal message's content. */
export type ContentPart = TextContentPart | ImageUrlContentPart;

/** A chat message, as sent in a request or kept in a conversation's history. */
export interface Message {
  /** The author of the message. */
  role: Role;
  /** The text of the message, or its text and image parts. */
  content?: string | ContentPart[] | null;
  /**
   * The reasoning the model produced before its answer, when the provider
   * returns it.
   */
  reasoning_content?: string | null;
  /** The tool calls the model asked for. */
  tool_calls?: ChatCompletionMessageToolCall[] | null;
  /** The ID of the tool call that a tool message answers. */
  tool_call_id?: string | null;
  /**
   * The name of the function whose result a tool message carries, or of the
   * participant who wrote another message.
   */
  name?: string | null;
  /** The model's refusal message, when it declined to answer. */
  refusal?: string | null;
}

/**
 * The message a model generated for a completion choice. It is a `Message`,
 * so it can go back into the conversation's history as it is.
 */
export interface ChatCompletionMessage extends Message {
  role: 'assistant';
  /** The text of the message, or null when the model only called tools. */
  content: string | null;
}

/** A breakdown of the tokens in a prompt. */
export interface PromptTokensDetails {
  /** The audio input tokens in the prompt. */
  audio_tokens?: number | null;
  /** The prompt tokens read from the provider's cache. */
  cached_tokens?: number | null;
}

/** A breakdown of the tokens in a completion. */
export interface CompletionTokensDetails {
  /** The tokens of a predicted output that appeared in the completion. */
  accepted_prediction_tokens?: number | null;
  /** The audio tokens the model generated. */
  audio_tokens?: number | null;
  /** The tokens the model generated for reasoning. */
  reasoning_tokens?: number | null;
  /**
   * The tokens of a predicted output that did not appear in the completion,
   * which still count as completion tokens.
   */
  rejected_prediction_tokens?: number | null;
}

/** The token usage of a request. */
export interface CompletionUsage {
  /** The number of tokens in the completion. */
  completion_tokens: number;
  /** The number of tokens in the prompt. */
  prompt_tokens: number;
  /** The number of tokens in the prompt and the completion. */
  total_tokens: number;
  /** A breakdown of the completion tokens. */
  completion_tokens_details?: CompletionTokensDetails | null;
  /** A breakdown of the prompt tokens. */
  prompt_tokens_details?: PromptTokensDetails | null;
}

/** A completion choice. */
export interface Choice {
  /** The position of the choice in the list of choices. */
  index: number;
  /** The message the model generated. */
  message: ChatCompletionMessage;
  /**
   * Why the model stopped, such as `stop`, `length`, `tool_calls`, or
   * `content_filter`. Providers can report other reasons, so it is not
   * limited to these values.
   */
  finish_reason: string | null;
  /** The log probabilities of the message tokens, when requested. */
  logprobs?: Record<string, unknown> | null;
  /**
   * The assistant and tool messages exchanged by the automatic tool loop,
   * ending with this choice's message. Absent when the loop did not run.
   */
  intermediate_messages?: Message[];
}

/** A chat completion response. */
export interface ChatCompletion {
  /** The unique identifier of the completion. */
  id: string;
  /** The object type, always `chat.completion`. */
  object: 'chat.completion';
  /** The Unix timestamp, in seconds, of when the completion was created. */
  created: number;
  /** The model that generated the completion. */
  model: string;
  /** The completion choices. */
  choices: Choice[];
  /** The token usage of the request, when the provider reports it. */
  usage?: CompletionUsage | null;
  /** The service tier that processed the request. */
  service_tier?: string | null;
  /** The backend configuration the model ran with. */
  system_fingerprint?: string | null;
  /**
   * The responses of the earlier turns of the automatic tool loop, oldest
   * first. Absent when the loop did not run.
   */
  intermediate_responses?: ChatCompletion[];
}

/** A fragment of a function call in a streamed tool call. */
export interface ChoiceDeltaFunction {
  /** The name of the function, sent with the first fragment. */
  name?: string | null;
  /** The next part of the JSON-encoded arguments. */
  arguments?: string | null;
}

/** A fragment of a tool call in a streamed message. */
export interface ChoiceDeltaToolCall {
  /**
   * The position of the tool call in the message, which joins the fragments
   * of one call.
   */
  index: number;
  /** The ID of the tool call, sent with the first fragment. */
  id?: string | null;
  /** The type of the tool, sent with the first fragment. */
  type?: 'function' | null;
  /** The fragment of the function call. */
  function?: ChoiceDeltaFunction | null;
  /**
   * Provider data that must go back with the call, as in
   * `ChatCompletionMessageToolCall.extra_content`.
   */
  extra_content?: Record<string, unknown> | null;
}

/** The change a stream chunk makes to a message. */
export interface ChoiceDelta {
  /** The author of the message, sent with the first chunk. */
  role?: Role | null;
  /** The next part of the text. */
  content?: string | null;
  /** The next part of the reasoning. */
  reasoning_content?: string | null;
  /** The fragments of tool calls. */
  tool_calls?: ChoiceDeltaToolCall[] | null;
  /** The next part of the refusal message. */
  refusal?: string | null;
}

/** A choice in a stream chunk. */
export interface StreamChoice {
  /** The position of the choice in the list of choices. */
  index: number;
  /** The change to the choice's message. */
  delta: ChoiceDelta;
  /** Why the model stopped, sent with the last chunk of the choice. */
  finish_reason: string | null;
  /** The log probabilities of the delta tokens, when requested. */
  logprobs?: Record<string, unknown> | null;
}

/** A chunk of a streamed chat completion. */
export interface ChatCompletionChunk {
  /** The unique identifier of the completion, the same in every chunk. */
  id: string;
  /** The object type, always `chat.completion.chunk`. */
  object: 'chat.completion.chunk';
  /** The Unix timestamp, in seconds, of when the completion was created. */
  created: number;
  /** The model that generates the completion. */
  model: string;
  /**
   * The choices the chunk changes, which is empty in a chunk that only
   * reports usage.
   */
  choices: StreamChoice[];
  /** The token usage of the request, in the chunk that reports it. */
  usage?: CompletionUsage | null;
  /** The service tier that processes the request. */
  service_tier?: string | null;
  /** The backend configuration the model runs with. */
  system_fingerprint?: string | null;
}

/** A function that a model may call, as described in a request. */
export interface FunctionDefinition {
  /** The name the model calls the function by. */
  name: string;
  /** Tells the model what the function does and when to call it. */
  description?: string;
  /** The JSON Schema of the arguments object. */
  parameters?: Record<string, unknown>;
  /** Whether OpenAI models must follow the schema exactly. */
  strict?: boolean | null;
}

/** A tool definition in a request, in the OpenAI format. */
export interface ChatCompletionTool {
  type: 'function';
  /** The function the model may call. */
  function: FunctionDefinition;
}

/**
 * Which tools the model may call: `none`, `auto` to let the model decide,
 * `required` for at least one, or the named function.
 */
export type ToolChoice =
  'none' | 'auto' | 'required' | {type: 'function'; function: {name: string}};

/** A response format for an answer in text, which is the default. */
export interface ResponseFormatText {
  type: 'text';
}

/** A response format for an answer that is a JSON object. */
export interface ResponseFormatJsonObject {
  type: 'json_object';
}

/** A response format for an answer in JSON that matches a JSON Schema. */
export interface ResponseFormatJsonSchema {
  type: 'json_schema';
  json_schema: {
    /**
     * The name of the format, of letters, digits, underscores, and dashes, at
     * most 64 characters.
     */
    name: string;
    /** Tells the model what the answer is for. */
    description?: string;
    /** The JSON Schema of the answer. */
    schema?: Record<string, unknown>;
    /** Whether OpenAI models must follow the schema exactly. */
    strict?: boolean | null;
  };
}

/** The format of a model's answer, such as JSON that matches a schema. */
export type ResponseFormat =
  ResponseFormatText | ResponseFormatJsonObject | ResponseFormatJsonSchema;

/**
 * The parameters of a request that a provider receives along with the model
 * and the messages.
 */
export interface ProviderRequestParams {
  /** The sampling temperature. */
  temperature?: number | null;
  /** The maximum number of tokens to generate. */
  max_tokens?: number | null;
  /** The nucleus sampling probability mass. */
  top_p?: number | null;
  /** Sequences that stop the generation. */
  stop?: string | readonly string[] | null;
  /** The tools the model may call. */
  tools?: readonly ChatCompletionTool[] | null;
  /** Which tools the model may call. */
  tool_choice?: ToolChoice | null;
  /**
   * The format of the answer, such as JSON that matches a schema. The
   * message's content is then the answer as JSON text.
   */
  response_format?: ResponseFormat | null;
  /** Other parameters, which the provider passes to its API as they are. */
  [parameter: string]: unknown;
}

/** A chat completion request. */
export interface ChatCompletionRequest extends ProviderRequestParams {
  /**
   * The provider and the model as `<provider>/<model>`, such as
   * `openai/gpt-5-mini`. The model ID may contain slashes.
   */
  model: string;
  /** The conversation so far, which the request does not modify. */
  messages: readonly Message[];
  /** Whether to stream the completion as chunks. */
  stream?: boolean | null;
  /**
   * The most requests to make in the automatic tool loop, which runs the
   * model's tool calls until it answers. The loop needs a `Tool`, made with
   * `tool`, for every function tool, and does not run without `tools`.
   */
  max_turns?: number | null;
}

/** Options for one request, which providers pass to their SDKs. */
export interface RequestOptions {
  /** Aborts the request, or the stream it returns, when signaled. */
  signal?: AbortSignal;
  /** The maximum time for the request, in milliseconds. */
  timeout?: number;
  /** Extra HTTP headers to send with the request. */
  headers?: Record<string, string>;
}
