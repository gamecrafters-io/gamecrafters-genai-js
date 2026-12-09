/**
 * @fileoverview The DeepSeek provider, on the `openai` SDK and DeepSeek's
 * compatible API.
 *
 * DeepSeek returns the reasoning of thinking mode as `reasoning_content`. Once
 * a request has tools, DeepSeek needs that reasoning back in the assistant
 * messages of later requests, so this provider keeps it in requests.
 *
 * DeepSeek's JSON output takes the `response_format` `{type: 'json_object'}`
 * but no JSON schema, so a `json_schema` format becomes a `json_object` one,
 * and a system message after the conversation gives the model the schema.
 *
 * ```ts
 * const client = new Client({deepseek: {apiKey: deepseekApiKey}});
 * const response = await client.chat.completions.create({
 *   model: 'deepseek/deepseek-flash',
 *   messages: [{role: 'user', content: 'Hello!'}],
 * });
 * ```
 *
 * Without a `baseURL` or an `apiKey`, the provider reads them from the
 * `DEEPSEEK_BASE_URL` and `DEEPSEEK_API_KEY` environment variables. Parameters
 * that OpenAI does not define, such as `thinking`, pass through to DeepSeek as
 * they are.
 */

import type {OpenAI} from 'openai';
import {GenAIError} from '../errors.js';
import type {Message, ProviderRequestParams} from '../framework/chat.js';
import {OpenAICompliantMessageConverter} from '../framework/converter.js';
import {OpenAIProvider, type OpenAIProviderConfig} from './openai.js';

const DEEPSEEK_BASE_URL = 'https://api.deepseek.com';
const DEEPSEEK_API_KEY = '';

/** Chat completions through the DeepSeek API. */
export class DeepSeekProvider extends OpenAIProvider {
  override readonly converter = new OpenAICompliantMessageConverter({
    sendReasoningContent: true,
  });

  /**
   * Creates the SDK client for the DeepSeek API. Throws a `GenAIError` if
   * neither `apiKey` nor `DEEPSEEK_API_KEY` is set.
   *
   * @param config Options of the SDK client, such as `baseURL`, which
   *     defaults to the `DEEPSEEK_BASE_URL` environment variable or else the
   *     DeepSeek API, `apiKey`, and `timeout`.
   */
  constructor(config: OpenAIProviderConfig = {}) {
    const apiKey =
      config.apiKey ?? (process.env.DEEPSEEK_API_KEY || DEEPSEEK_API_KEY);
    // Without a key, the SDK would send OPENAI_API_KEY to DeepSeek.
    if (!apiKey) {
      throw new GenAIError(
        'No DeepSeek API key: set apiKey in the provider config or the ' +
          'DEEPSEEK_API_KEY environment variable.',
        {provider: 'deepseek'},
      );
    }
    super({
      ...config,
      apiKey,
      baseURL:
        config.baseURL ?? (process.env.DEEPSEEK_BASE_URL || DEEPSEEK_BASE_URL),
    });
  }

  protected override get providerName(): string {
    return 'DeepSeek';
  }

  protected override get providerKey(): string {
    return 'deepseek';
  }

  /**
   * Returns the body of a request, apart from `stream`. A `json_schema`
   * response format becomes `{type: 'json_object'}`, and its schema goes to
   * the model in a system message after the conversation.
   */
  protected override requestBody(
    model: string,
    messages: readonly Message[],
    params: ProviderRequestParams,
  ): OpenAI.Chat.ChatCompletionCreateParamsNonStreaming {
    const body = super.requestBody(model, messages, params);
    const responseFormat = params.response_format;
    if (responseFormat?.type !== 'json_schema') {
      return body;
    }
    return {
      ...body,
      response_format: {type: 'json_object'},
      messages: [
        ...body.messages,
        {
          role: 'system',
          content: jsonInstruction(responseFormat.json_schema?.schema),
        },
      ],
    };
  }
}

/**
 * Returns the instruction to answer in JSON that matches `schema`. DeepSeek's
 * JSON output needs the word "JSON" in the prompt, and the model a
 * description of the object to write.
 */
function jsonInstruction(schema: Record<string, unknown> | undefined): string {
  if (schema == null) {
    return 'Reply with a JSON object.';
  }
  return (
    'Reply with a JSON object that matches this JSON schema, rather than ' +
    `the schema itself: ${JSON.stringify(schema)}`
  );
}
