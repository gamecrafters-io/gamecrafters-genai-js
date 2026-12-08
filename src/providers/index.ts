/**
 * @fileoverview The built-in provider adapters, one module per provider.
 *
 * `ProviderFactory` runs a provider's loader only when it creates that
 * provider, so an adapter and the SDK it imports load on first use, and a
 * provider whose SDK is not installed fails only when it is used.
 */

import type {ProviderLoader} from '../provider.js';

/** The loaders of the built-in providers, by provider key. */
export const BUILT_IN_PROVIDERS: ReadonlyMap<string, ProviderLoader> = new Map<
  string,
  ProviderLoader
>([
  ['anthropic', async () => (await import('./anthropic.js')).AnthropicProvider],
  ['deepseek', async () => (await import('./deepseek.js')).DeepSeekProvider],
  ['google', async () => (await import('./google.js')).GoogleProvider],
  ['openai', async () => (await import('./openai.js')).OpenAIProvider],
]);
