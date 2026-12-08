/**
 * @fileoverview The DeepSeek provider, on the `openai` SDK and DeepSeek's
 * compatible API.
 *
 * DeepSeek returns the reasoning of thinking mode as `reasoning_content`. Once
 * a request has tools, DeepSeek needs that reasoning back in the assistant
 * messages of later requests, so this provider keeps it in requests.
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

import {GenAIError} from '../errors.js';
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
}
