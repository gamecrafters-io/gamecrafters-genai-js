/**
 * @fileoverview The provider contract and the factory that loads providers.
 *
 * A provider adapter defines a concrete `Provider` subclass for one LLM
 * provider. `ProviderFactory` keeps a loader for each provider key and runs it
 * only when it creates that provider, so an adapter and the SDK behind it are
 * imported only once the provider is used:
 *
 * ```ts
 * const provider = await ProviderFactory.createProvider('openai', {apiKey});
 * const response = await provider.chatCompletionsCreate('gpt-5-mini', [
 *   {role: 'user', content: 'Hello!'},
 * ]);
 * ```
 */

import type {
  ChatCompletion,
  ChatCompletionChunk,
  Message,
  ProviderRequestParams,
  RequestOptions,
} from './framework/chat.js';
import {BUILT_IN_PROVIDERS} from './providers/index.js';

/** Options for an `LLMError`. */
export interface LLMErrorOptions extends ErrorOptions {
  /** The key of the provider that failed, such as `openai`. */
  provider?: string;
}

/** An error raised by a provider or its SDK. */
export class LLMError extends Error {
  /** The key of the provider that failed, when known. */
  readonly provider: string | undefined;

  constructor(message: string, options: LLMErrorOptions = {}) {
    super(message, options);
    this.name = 'LLMError';
    this.provider = options.provider;
  }
}

/**
 * The configuration of a provider: the options that its constructor takes,
 * which each provider defines. Built-in providers take a `baseURL`, the
 * server to send requests to in place of the provider's API, and an `apiKey`,
 * and read each from an environment variable when it is not given.
 */
export type ProviderConfig = Record<string, unknown>;

/** A concrete provider class, constructed with the provider's configuration. */
export type ProviderClass = new (config: ProviderConfig) => Provider;

/**
 * Returns a provider class, usually by importing the module that defines it.
 */
export type ProviderLoader = () => ProviderClass | Promise<ProviderClass>;

/**
 * A chat completions adapter for one LLM provider.
 *
 * Subclasses implement `chatCompletionsCreate`, and override
 * `chatCompletionsCreateStream` when their SDK can stream.
 */
export abstract class Provider {
  /**
   * Creates a chat completion. Rejects with an `LLMError` when the provider
   * fails to create it.
   *
   * @param model The provider's name for the model, without the provider key.
   * @param messages The conversation, which providers do not modify.
   * @param params Request parameters in the OpenAI format, such as
   *     `temperature`, `max_tokens`, and `tools`.
   * @param options Options for this request, such as an abort signal.
   * @return The completion, in the canonical format.
   */
  abstract chatCompletionsCreate(
    model: string,
    messages: readonly Message[],
    params?: ProviderRequestParams,
    options?: RequestOptions,
  ): Promise<ChatCompletion>;

  /**
   * Streams a chat completion. Takes the same arguments as
   * `chatCompletionsCreate`. The default throws an `LLMError`, since
   * streaming needs the provider's support.
   *
   * @return The chunks of the completion, in order.
   */
  chatCompletionsCreateStream(
    _model: string,
    _messages: readonly Message[],
    _params?: ProviderRequestParams,
    _options?: RequestOptions,
  ): AsyncIterable<ChatCompletionChunk> {
    throw new LLMError(
      `${this.constructor.name} does not support streaming chat completions.`,
    );
  }
}

/**
 * Creates providers from the loaders registered by provider key.
 *
 * The built-in providers load on first use. `registerProvider` adds a custom
 * provider, or replaces a built-in one.
 */
export class ProviderFactory {
  private static readonly registeredProviders = new Map<
    string,
    ProviderLoader
  >();

  /**
   * Registers the loader of a provider, replacing any provider of the same
   * key. The loader runs only when the factory creates the provider.
   *
   * @param providerKey The key that models name the provider by, as in
   *     `<provider>/<model>`. It cannot be empty or contain a slash.
   */
  static registerProvider(providerKey: string, loader: ProviderLoader): void {
    if (providerKey === '' || providerKey.includes('/')) {
      throw new TypeError(
        `Invalid provider key "${providerKey}": it must be non-empty and ` +
          'without slashes.',
      );
    }
    ProviderFactory.registeredProviders.set(providerKey, loader);
  }

  /** Returns the keys of the providers that the factory can create, sorted. */
  static getSupportedProviders(): string[] {
    const keys = new Set([
      ...BUILT_IN_PROVIDERS.keys(),
      ...ProviderFactory.registeredProviders.keys(),
    ]);
    return [...keys].sort();
  }

  /**
   * Creates a provider, running its loader. Throws a `TypeError` for an
   * unsupported provider key, and an `LLMError` that says what to install
   * when the provider needs a package that is not installed.
   *
   * @param providerKey The key of the provider, such as `openai`.
   * @param config The configuration that the provider's constructor takes.
   * @return A new instance of the provider.
   */
  static async createProvider(
    providerKey: string,
    config: ProviderConfig = {},
  ): Promise<Provider> {
    const loader =
      ProviderFactory.registeredProviders.get(providerKey) ??
      BUILT_IN_PROVIDERS.get(providerKey);
    if (loader === undefined) {
      throw unsupportedProviderError(providerKey);
    }
    let providerClass: ProviderClass;
    try {
      providerClass = await loader();
    } catch (error) {
      const packageName = missingPackageName(error);
      if (packageName === undefined) {
        throw error;
      }
      throw new LLMError(
        `The ${providerKey} provider needs the ${packageName} package, ` +
          `which is not installed. Install it with ` +
          `\`npm install ${packageName}\`.`,
        {provider: providerKey, cause: error},
      );
    }
    return new providerClass(config);
  }
}

/**
 * Returns the error for a provider key that `ProviderFactory` cannot create a
 * provider for, listing the keys it can.
 */
export function unsupportedProviderError(providerKey: string): TypeError {
  const supportedProviders = ProviderFactory.getSupportedProviders();
  return new TypeError(
    `Unsupported provider "${providerKey}"; the supported providers are: ` +
      `${supportedProviders.join(', ')}.`,
  );
}

/**
 * Returns the package that `error` reports missing, when it is the error that
 * Node.js and Bun throw for an import of a package that is not installed.
 */
function missingPackageName(error: unknown): string | undefined {
  if (
    typeof error !== 'object' ||
    error === null ||
    !('code' in error) ||
    error.code !== 'ERR_MODULE_NOT_FOUND' ||
    !('message' in error) ||
    typeof error.message !== 'string'
  ) {
    return undefined;
  }
  return /Cannot find package ['"]([^'"]+)['"]/.exec(error.message)?.[1];
}
