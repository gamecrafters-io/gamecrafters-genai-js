/**
 * @fileoverview The errors that providers throw, and the helpers that build
 * them.
 *
 * A provider throws a `GenAIError` for its own failures and for its SDK's.
 * Provider adapters build the error for a failed request with `requestError`,
 * and the one for a configuration that the SDK rejects with
 * `clientCreationError`, so that every provider reports them alike:
 *
 * ```ts
 * try {
 *   response = await this.client.messages.create(request, options);
 * } catch (error) {
 *   if (error instanceof AnthropicError) {
 *     throw requestError(PROVIDER_NAME, PROVIDER_KEY, error);
 *   }
 *   throw error;
 * }
 * ```
 */

/** Options for a `GenAIError`. */
export interface GenAIErrorOptions extends ErrorOptions {
  /** The key of the provider that failed, such as `openai`. */
  provider?: string;
}

/** An error raised by a provider or its SDK. */
export class GenAIError extends Error {
  /** The key of the provider that failed, when known. */
  readonly provider: string | undefined;

  constructor(message: string, options: GenAIErrorOptions = {}) {
    super(message, options);
    this.name = 'GenAIError';
    this.provider = options.provider;
  }
}

/**
 * Returns the error to throw when the SDK rejects a provider's configuration.
 *
 * @param providerName The name of the provider, such as `OpenAI`.
 * @param providerKey The key of the provider, such as `openai`.
 * @param error The SDK's error, which becomes the cause.
 * @return A `GenAIError` that names the provider and the SDK's error.
 */
export function clientCreationError(
  providerName: string,
  providerKey: string,
  error: unknown,
): GenAIError {
  return new GenAIError(
    `Could not create the ${providerName} client: ${errorMessage(error)}`,
    {provider: providerKey, cause: error},
  );
}

/**
 * Returns the error to throw for a failed SDK request.
 *
 * @param providerName The name of the provider, such as `OpenAI`.
 * @param providerKey The key of the provider, such as `openai`.
 * @param error The SDK's error, which becomes the cause.
 * @return A `GenAIError` that names the provider and the SDK's error.
 */
export function requestError(
  providerName: string,
  providerKey: string,
  error: unknown,
): GenAIError {
  return new GenAIError(
    `The ${providerName} request failed: ${errorMessage(error)}`,
    {provider: providerKey, cause: error},
  );
}

/** Returns the message of an error, or the value as a string. */
export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
