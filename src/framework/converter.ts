/**
 * @fileoverview Conversion between canonical messages and provider formats.
 *
 * `OpenAICompliantMessageConverter` serves the providers whose APIs speak the
 * OpenAI Chat Completions format. The functions are shared by the converters
 * of providers with formats of their own.
 *
 * ```ts
 * const messageConverter = new OpenAICompliantMessageConverter();
 * const requestMessages = messageConverter.convertRequest(messages);
 * const completion = messageConverter.convertResponse(sdkResponse);
 * ```
 */

import type {
  ChatCompletion,
  ChatCompletionChunk,
  ContentPart,
  Message,
} from './chat.js';

const DATA_URL_PATTERN = /^data:([\w.+-]+\/[\w.+-]+);base64,(.*)$/is;

/** Options for an `OpenAICompliantMessageConverter`. */
export interface OpenAICompliantMessageConverterOptions {
  /**
   * Whether requests keep the `reasoning_content` of assistant messages,
   * which OpenAI does not define but DeepSeek needs back.
   */
  sendReasoningContent?: boolean;
}

/** Converts between canonical messages and the OpenAI wire format. */
export class OpenAICompliantMessageConverter {
  /** Whether requests keep the `reasoning_content` of assistant messages. */
  readonly sendReasoningContent: boolean;

  constructor({
    sendReasoningContent = false,
  }: OpenAICompliantMessageConverterOptions = {}) {
    this.sendReasoningContent = sendReasoningContent;
  }

  /**
   * Converts messages into the `messages` of a request.
   *
   * The messages lose their fields that are null or undefined, and their
   * `reasoning_content` unless `sendReasoningContent` is set; every tool call
   * loses its `extra_content`, which the OpenAI format does not define. The
   * caller's messages are not modified.
   *
   * @param messages The conversation.
   * @return New messages in the OpenAI format.
   */
  convertRequest(messages: readonly Message[]): Message[] {
    return messages.map(
      ({
        reasoning_content: reasoningContent,
        tool_calls: toolCalls,
        ...message
      }) => {
        const converted = withoutUnsetValues(message) as Message;
        if (this.sendReasoningContent && reasoningContent != null) {
          converted.reasoning_content = reasoningContent;
        }
        if (toolCalls) {
          converted.tool_calls = toolCalls.map(
            ({extra_content: extraContent, ...toolCall}) => toolCall,
          );
        }
        return converted;
      },
    );
  }

  /**
   * Converts an OpenAI-shaped response into a canonical completion.
   *
   * @param response The response, as the SDK returns it.
   * @return A copy of the response as plain data, with every field the API
   *     returned, including fields that only some providers add, such as
   *     `reasoning_content`.
   */
  convertResponse(response: object): ChatCompletion {
    // The canonical types describe the OpenAI format, which the response is
    // in already.
    return structuredClone(response) as ChatCompletion;
  }

  /**
   * Converts an OpenAI-shaped stream chunk into a canonical chunk.
   *
   * @param chunk The chunk, as the SDK returns it.
   * @return A copy of the chunk as plain data, with every field the API
   *     returned.
   */
  convertChunk(chunk: object): ChatCompletionChunk {
    // The canonical types describe the OpenAI format, which the chunk is in
    // already.
    return structuredClone(chunk) as ChatCompletionChunk;
  }
}

/**
 * Returns the text of a message's content.
 *
 * @param content A string, content parts, or nothing.
 * @return The string, or the texts of the text parts joined by newlines.
 *     Parts of other types are skipped.
 */
export function contentText(
  content: string | readonly ContentPart[] | null | undefined,
): string {
  if (!content) {
    return '';
  }
  if (typeof content === 'string') {
    return content;
  }
  return content
    .flatMap((part) => (part.type === 'text' && part.text ? [part.text] : []))
    .join('\n');
}

/** The parts of a base64 data URL. */
export interface DataUrl {
  /** The media type, in lowercase, such as `image/png`. */
  mediaType: string;
  /** The base64-encoded data. */
  data: string;
}

/**
 * Splits a base64 data URL into its media type and data.
 *
 * @param url The URL of an `image_url` content part.
 * @return The parts of a `data:<media type>;base64,<data>` URL, or undefined
 *     for another URL.
 */
export function parseDataUrl(url: string): DataUrl | undefined {
  const match = DATA_URL_PATTERN.exec(url);
  if (match === null) {
    return undefined;
  }
  const [, mediaType = '', data = ''] = match;
  return {mediaType: mediaType.toLowerCase(), data};
}

/**
 * Parses the arguments of a tool call. Throws a `TypeError` if they are not a
 * JSON-encoded object.
 *
 * @param args The JSON-encoded arguments, or the arguments as an object.
 * @return A new object with the arguments; empty arguments give an empty
 *     object.
 */
export function parseArguments(
  args: string | Readonly<Record<string, unknown>> | null | undefined,
): Record<string, unknown> {
  if (!args) {
    return {};
  }
  if (typeof args !== 'string') {
    return {...args};
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(args);
  } catch (error) {
    throw new TypeError(
      `Tool call arguments must be a JSON object, got ${JSON.stringify(args)}.`,
      {cause: error},
    );
  }
  if (!isRecord(parsed)) {
    throw new TypeError(
      `Tool call arguments must be a JSON object, got ${JSON.stringify(args)}.`,
    );
  }
  return parsed;
}

/**
 * Returns a copy of `record` without the properties that are null or
 * undefined, which the canonical types use for fields that are not set.
 */
export function withoutUnsetValues<T extends object>(record: T): Partial<T> {
  return Object.fromEntries(
    Object.entries(record).filter(([, value]) => value != null),
  ) as Partial<T>;
}

/** Returns whether `value` is an object that is neither null nor an array. */
export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
