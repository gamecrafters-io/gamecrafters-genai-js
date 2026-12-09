/**
 * @fileoverview The OpenAI provider, on the official `openai` SDK.
 *
 * Requests and responses keep the Chat Completions format, so the adapter
 * only removes the fields that OpenAI does not define and wraps SDK errors.
 *
 * ```ts
 * const client = new Client({openai: {apiKey: openaiApiKey}});
 * const response = await client.chat.completions.create({
 *   model: 'openai/gpt-5-mini',
 *   messages: [{role: 'user', content: 'Hello!'}],
 * });
 * ```
 *
 * Without a `baseURL` or an `apiKey`, the provider reads them from the
 * `OPENAI_BASE_URL` and `OPENAI_API_KEY` environment variables.
 */

import {OpenAI, OpenAIError, type ClientOptions} from 'openai';
import {clientCreationError, requestError} from '../errors.js';
import type {
  ChatCompletion,
  ChatCompletionChunk,
  Message,
  ProviderRequestParams,
  RequestOptions,
} from '../framework/chat.js';
import {OpenAICompliantMessageConverter} from '../framework/converter.js';
import {Provider} from '../provider.js';

/**
 * The configuration of an OpenAI provider: the options of the SDK client,
 * such as `baseURL`, `apiKey`, `timeout`, and `maxRetries`.
 */
export type OpenAIProviderConfig = ClientOptions;

/** Chat completions through the OpenAI API. */
export class OpenAIProvider extends Provider {
  /** The SDK client. */
  readonly client: OpenAI;
  /** The converter between canonical messages and the OpenAI format. */
  readonly converter = new OpenAICompliantMessageConverter();

  /**
   * Creates the SDK client. Throws a `GenAIError` if the SDK rejects the
   * configuration, such as when no API key is set.
   */
  constructor(config: OpenAIProviderConfig = {}) {
    super();
    try {
      this.client = new OpenAI({
        ...config,
        apiKey: config.apiKey ?? process.env.OPENAI_API_KEY,
      });
    } catch (error) {
      if (error instanceof OpenAIError) {
        throw clientCreationError(this.providerName, this.providerKey, error);
      }
      throw error;
    }
  }

  /** The name of the provider in error messages. */
  protected get providerName(): string {
    return 'OpenAI';
  }

  /** The key of the provider, as in `<provider>/<model>` models. */
  protected get providerKey(): string {
    return 'openai';
  }

  override async chatCompletionsCreate(
    model: string,
    messages: readonly Message[],
    params: ProviderRequestParams = {},
    options?: RequestOptions,
  ): Promise<ChatCompletion> {
    const body = this.requestBody(model, messages, params);
    let response: OpenAI.Chat.ChatCompletion;
    try {
      response = await this.client.chat.completions.create(
        {...body, stream: false},
        options,
      );
    } catch (error) {
      if (error instanceof OpenAIError) {
        throw requestError(this.providerName, this.providerKey, error);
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
    const body = this.requestBody(model, messages, params);
    try {
      const stream = await this.client.chat.completions.create(
        {...body, stream: true},
        options,
      );
      for await (const chunk of stream) {
        yield this.converter.convertChunk(chunk);
      }
    } catch (error) {
      if (error instanceof OpenAIError) {
        throw requestError(this.providerName, this.providerKey, error);
      }
      throw error;
    }
  }

  /** Returns the body of a request, apart from `stream`. */
  protected requestBody(
    model: string,
    messages: readonly Message[],
    params: ProviderRequestParams,
  ): OpenAI.Chat.ChatCompletionCreateParamsNonStreaming {
    // The parameters pass through as they are, for the API to check, so that
    // parameters of OpenAI-compatible APIs work too.
    return {
      ...params,
      model,
      messages: this.converter.convertRequest(messages),
    } as OpenAI.Chat.ChatCompletionCreateParamsNonStreaming;
  }
}
