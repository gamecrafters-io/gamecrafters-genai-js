import {describe, expect, expectTypeOf, it, vi} from 'vitest';
import type {ChatCompletion, Message} from '../../src/framework/chat.js';
import {LLMError, Provider, ProviderFactory} from '../../src/provider.js';
import {AnthropicProvider} from '../../src/providers/anthropic.js';
import {DeepSeekProvider} from '../../src/providers/deepseek.js';
import {GeminiProvider} from '../../src/providers/gemini.js';
import {OpenAIProvider} from '../../src/providers/openai.js';

/** Answers every request with its greeting and the number of messages. */
class EchoProvider extends Provider {
  readonly greeting: string;

  constructor({greeting = 'Echo'}: {greeting?: string} = {}) {
    super();
    this.greeting = greeting;
  }

  chatCompletionsCreate(
    model: string,
    messages: readonly Message[],
  ): Promise<ChatCompletion> {
    return Promise.resolve({
      id: 'echo',
      object: 'chat.completion',
      created: 0,
      model,
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: `${this.greeting} (${messages.length})`,
          },
          finish_reason: 'stop',
        },
      ],
    });
  }
}

/** Shouts its greeting. */
class LoudProvider extends EchoProvider {
  constructor() {
    super({greeting: 'ECHO'});
  }
}

/** The error that Node.js throws for an import that finds no module. */
function moduleNotFound(message: string): Error {
  return Object.assign(new Error(message), {code: 'ERR_MODULE_NOT_FOUND'});
}

async function contentOf(provider: Provider): Promise<string | null> {
  const response = await provider.chatCompletionsCreate('echo-1', [
    {role: 'user', content: 'Hello!'},
  ]);
  return response.choices[0]?.message.content ?? null;
}

describe('LLMError', () => {
  it('keeps the provider and the cause', () => {
    const cause = new Error('Rate limited.');

    const error = new LLMError('The request failed.', {
      provider: 'openai',
      cause,
    });

    expect(error).toBeInstanceOf(Error);
    expect(error.name).toBe('LLMError');
    expect(error.message).toBe('The request failed.');
    expect(error.provider).toBe('openai');
    expect(error.cause).toBe(cause);
  });

  it('has no provider or cause unless given', () => {
    const error = new LLMError('The request failed.');

    expect(error.provider).toBeUndefined();
    expect(error).not.toHaveProperty('cause');
  });
});

describe('Provider', () => {
  it('needs a subclass to create completions', () => {
    expectTypeOf<typeof Provider>().not.toExtend<new () => Provider>();
  });

  it('does not stream unless a subclass does', () => {
    const echo = new EchoProvider();

    expect(() => echo.chatCompletionsCreateStream('echo-1', [])).toThrow(
      new LLMError('EchoProvider does not support streaming chat completions.'),
    );
  });
});

describe('ProviderFactory', () => {
  it('registers the built-in providers', () => {
    expect(ProviderFactory.getSupportedProviders()).toEqual(
      expect.arrayContaining(['anthropic', 'deepseek', 'gemini', 'openai']),
    );
  });

  it.each([
    ['anthropic', AnthropicProvider],
    ['deepseek', DeepSeekProvider],
    ['gemini', GeminiProvider],
    ['openai', OpenAIProvider],
  ] as const)(
    'creates the built-in %s provider',
    async (providerKey, providerClass) => {
      const provider = await ProviderFactory.createProvider(providerKey, {
        apiKey: 'test-key',
      });

      expect(provider).toBeInstanceOf(providerClass);
    },
  );

  it('lists the registered providers, sorted', () => {
    ProviderFactory.registerProvider('zeta', () => EchoProvider);
    ProviderFactory.registerProvider('alpha', () => EchoProvider);

    const providers = ProviderFactory.getSupportedProviders();

    expect(providers).toEqual(expect.arrayContaining(['alpha', 'zeta']));
    expect(providers).toEqual(providers.toSorted());
  });

  it('runs a loader only when it creates the provider', async () => {
    const loader = vi.fn(() => Promise.resolve(EchoProvider));
    ProviderFactory.registerProvider('lazy', loader);
    expect(loader).not.toHaveBeenCalled();

    const provider = await ProviderFactory.createProvider('lazy', {
      greeting: 'Hi',
    });

    expect(loader).toHaveBeenCalledOnce();
    expect(provider).toBeInstanceOf(EchoProvider);
    expect(await contentOf(provider)).toBe('Hi (1)');
  });

  it('creates a provider without a configuration', async () => {
    ProviderFactory.registerProvider('plain', () => EchoProvider);

    const provider = await ProviderFactory.createProvider('plain');

    expect(await contentOf(provider)).toBe('Echo (1)');
  });

  it('replaces a provider registered under the same key', async () => {
    ProviderFactory.registerProvider('echo', () => EchoProvider);
    ProviderFactory.registerProvider('echo', () => LoudProvider);

    const provider = await ProviderFactory.createProvider('echo');

    expect(provider).toBeInstanceOf(LoudProvider);
  });

  it.each(['', 'my:provider'])(
    'rejects the key "%s", which models cannot name',
    (providerKey) => {
      expect(() =>
        ProviderFactory.registerProvider(providerKey, () => EchoProvider),
      ).toThrow(TypeError);
    },
  );

  it('rejects an unsupported provider key', async () => {
    ProviderFactory.registerProvider('known', () => EchoProvider);

    await expect(ProviderFactory.createProvider('unknown')).rejects.toThrow(
      /^Unsupported provider "unknown"; the supported providers are: .*known/,
    );
    await expect(ProviderFactory.createProvider('unknown')).rejects.toThrow(
      TypeError,
    );
  });

  it.each([
    'fake-sdk-that-is-not-installed',
    '@fake-scope/sdk-that-is-not-installed',
  ])(
    'says how to install %s when the loader cannot import it',
    async (packageName) => {
      ProviderFactory.registerProvider('missing_sdk', async () => {
        await import(/* @vite-ignore */ packageName);
        return EchoProvider;
      });

      const error: unknown = await ProviderFactory.createProvider(
        'missing_sdk',
      ).catch((e: unknown) => e);

      expect(error).toBeInstanceOf(LLMError);
      expect(error).toMatchObject({
        message:
          `The missing_sdk provider needs the ${packageName} package, which ` +
          `is not installed. Install it with \`npm install ${packageName}\`.`,
        provider: 'missing_sdk',
        cause: {code: 'ERR_MODULE_NOT_FOUND'},
      });
    },
  );

  it('reads the package from the error that Bun throws', async () => {
    ProviderFactory.registerProvider('bun', () => {
      throw moduleNotFound(
        'Cannot find package "openai" from "/app/build/index.js"',
      );
    });

    await expect(ProviderFactory.createProvider('bun')).rejects.toThrow(
      'Install it with `npm install openai`.',
    );
  });

  it.each([
    new Error('The adapter is broken.'),
    moduleNotFound(
      "Cannot find module '/app/build/openai.js' imported from " +
        '/app/build/index.js',
    ),
  ])('rethrows any other error of a loader: $message', async (failure) => {
    ProviderFactory.registerProvider('broken', () => {
      throw failure;
    });

    await expect(ProviderFactory.createProvider('broken')).rejects.toBe(
      failure,
    );
  });
});
