import {
  beforeEach,
  describe,
  expect,
  expectTypeOf,
  it,
  vi,
  type MockInstance,
} from 'vitest';
import {Client, type Completions} from '../../src/client.js';
import type {
  ChatCompletion,
  ChatCompletionChunk,
  Message,
  ProviderRequestParams,
  RequestOptions,
} from '../../src/framework/chat.js';
import {
  Provider,
  ProviderFactory,
  type ProviderClass,
  type ProviderLoader,
} from '../../src/provider.js';

interface Call {
  method: 'create' | 'stream';
  model: string;
  messages: readonly Message[];
  params: ProviderRequestParams | undefined;
  options: RequestOptions | undefined;
}

/** The fake providers created in the current test, oldest first. */
const instances: FakeProvider[] = [];

/** Records its calls and answers with the content it was configured with. */
class FakeProvider extends Provider {
  readonly calls: Call[] = [];
  readonly content: string;
  readonly reasoningContent: string | undefined;

  constructor({
    content = 'Hello!',
    reasoningContent,
  }: {content?: string; reasoningContent?: string} = {}) {
    super();
    this.content = content;
    this.reasoningContent = reasoningContent;
    instances.push(this);
  }

  chatCompletionsCreate(
    model: string,
    messages: readonly Message[],
    params?: ProviderRequestParams,
    options?: RequestOptions,
  ): Promise<ChatCompletion> {
    this.calls.push({method: 'create', model, messages, params, options});
    return Promise.resolve({
      id: 'fake',
      object: 'chat.completion',
      created: 0,
      model,
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: this.content,
            reasoning_content: this.reasoningContent,
          },
          finish_reason: 'stop',
        },
      ],
    });
  }

  override async *chatCompletionsCreateStream(
    model: string,
    messages: readonly Message[],
    params?: ProviderRequestParams,
    options?: RequestOptions,
  ): AsyncGenerator<ChatCompletionChunk> {
    this.calls.push({method: 'stream', model, messages, params, options});
    yield await Promise.resolve<ChatCompletionChunk>({
      id: 'fake',
      object: 'chat.completion.chunk',
      created: 0,
      model,
      choices: [
        {index: 0, delta: {content: this.content}, finish_reason: null},
      ],
    });
  }
}

/**
 * Returns a loader that resolves a macrotask later, so that concurrent
 * requests overlap while the provider is being created.
 */
function slowly(providerClass: ProviderClass): ProviderLoader {
  return () =>
    new Promise((resolve) => {
      setTimeout(() => {
        resolve(providerClass);
      }, 5);
    });
}

async function contentOf(client: Client, model = 'fake:m'): Promise<unknown> {
  const response = await client.chat.completions.create({model, messages: []});
  return response.choices[0]?.message.content;
}

let createProvider: MockInstance<typeof ProviderFactory.createProvider>;

beforeEach(() => {
  instances.length = 0;
  ProviderFactory.registerProvider('fake', slowly(FakeProvider));
  ProviderFactory.registerProvider('other', slowly(FakeProvider));
  createProvider = vi.spyOn(ProviderFactory, 'createProvider');
  return () => {
    createProvider.mockRestore();
  };
});

describe('Client', () => {
  it('routes the model to its provider', async () => {
    const messages: Message[] = [{role: 'user', content: 'Hi'}];

    const response = await new Client().chat.completions.create({
      model: 'fake:fake-model',
      messages,
      temperature: 0.2,
    });

    expect(response.choices[0]?.message.content).toBe('Hello!');
    expect(createProvider).toHaveBeenCalledExactlyOnceWith('fake', undefined);
    expect(instances[0]?.calls).toEqual([
      {
        method: 'create',
        model: 'fake-model',
        messages,
        params: {temperature: 0.2},
        options: undefined,
      },
    ]);
  });

  it('splits the model at the first colon', async () => {
    await contentOf(new Client(), 'fake:org/model:v1');

    expect(instances[0]?.calls[0]?.model).toBe('org/model:v1');
  });

  it.each(['fake-model', ':fake-model', 'fake:'])(
    'rejects the model "%s", which lacks a provider or a name',
    async (model) => {
      await expect(contentOf(new Client(), model)).rejects.toThrow(
        new TypeError(
          `Invalid model "${model}"; expected the format ` +
            '"<provider>:<model>", such as "openai:gpt-5-mini".',
        ),
      );
      expect(createProvider).not.toHaveBeenCalled();
    },
  );

  it('rejects an unsupported provider', async () => {
    await expect(contentOf(new Client(), 'nope:m')).rejects.toThrow(
      /^Unsupported provider "nope"; the supported providers are: .*fake, .*other/,
    );
    expect(createProvider).not.toHaveBeenCalled();
  });

  it('creates each provider once, with its configuration', async () => {
    const client = new Client({fake: {content: 'Configured.'}});

    expect(await contentOf(client, 'fake:a')).toBe('Configured.');
    await contentOf(client, 'fake:b');
    await contentOf(client, 'other:c');

    expect(createProvider.mock.calls).toEqual([
      ['fake', {content: 'Configured.'}],
      ['other', undefined],
    ]);
    expect(instances.map((provider) => provider.calls.length)).toEqual([2, 1]);
  });

  it('shares one provider between concurrent first requests', async () => {
    const client = new Client();

    await Promise.all(Array.from({length: 8}, () => contentOf(client)));

    expect(createProvider).toHaveBeenCalledOnce();
    expect(instances).toHaveLength(1);
    expect(instances[0]?.calls).toHaveLength(8);
  });

  it('creates a provider again after it failed to be created', async () => {
    const failure = new Error('The provider needs an API key.');
    ProviderFactory.registerProvider(
      'fake',
      vi
        .fn<ProviderLoader>()
        .mockRejectedValueOnce(failure)
        .mockResolvedValue(FakeProvider),
    );
    const client = new Client();

    await expect(contentOf(client)).rejects.toBe(failure);

    expect(await contentOf(client)).toBe('Hello!');
    expect(createProvider).toHaveBeenCalledTimes(2);
  });

  it('creates a provider again with the configuration it gets', async () => {
    const client = new Client({fake: {content: 'Old.'}});
    await contentOf(client);

    client.configure({fake: {content: 'New.'}});

    expect(await contentOf(client)).toBe('New.');
    expect(createProvider).toHaveBeenCalledTimes(2);
  });

  it('copies the provider configurations', async () => {
    const config = {content: 'Original.'};
    const client = new Client({fake: config});

    config.content = 'Changed.';

    expect(await contentOf(client)).toBe('Original.');
  });

  it('rejects the configuration of an unsupported provider', () => {
    expect(() => new Client({nope: {apiKey: 'key'}})).toThrow(
      /^Unsupported provider "nope"/,
    );
  });

  it('changes no configuration when a key is unsupported', async () => {
    const client = new Client({fake: {content: 'Kept.'}});

    expect(() =>
      client.configure({fake: {content: 'Lost.'}, nope: {}}),
    ).toThrow(TypeError);

    expect(await contentOf(client)).toBe('Kept.');
  });
});

describe('Completions', () => {
  it('passes the request options to the provider', async () => {
    const controller = new AbortController();
    const options: RequestOptions = {
      signal: controller.signal,
      timeout: 5000,
      headers: {'x-request-id': 'request-1'},
    };

    await new Client().chat.completions.create(
      {model: 'fake:m', messages: []},
      options,
    );

    expect(instances[0]?.calls[0]?.options).toBe(options);
    expect(instances[0]?.calls[0]?.options?.signal).toBe(controller.signal);
  });

  it('streams the completion from the provider', async () => {
    const {signal} = new AbortController();

    const stream = await new Client().chat.completions.create(
      {model: 'fake:m', messages: [], stream: true, max_tokens: 3},
      {signal},
    );
    const chunks = await Array.fromAsync(stream);

    expect(chunks.map((chunk) => chunk.choices[0]?.delta.content)).toEqual([
      'Hello!',
    ]);
    expect(instances[0]?.calls).toEqual([
      {
        method: 'stream',
        model: 'm',
        messages: [],
        params: {max_tokens: 3},
        options: {signal},
      },
    ]);
  });

  it('types the result by the stream parameter', () => {
    function streamed(completions: Completions) {
      return completions.create({model: 'fake:m', messages: [], stream: true});
    }
    function completed(completions: Completions) {
      return completions.create({model: 'fake:m', messages: []});
    }
    function notStreamed(completions: Completions) {
      return completions.create({model: 'fake:m', messages: [], stream: false});
    }
    function either(completions: Completions, stream: boolean) {
      return completions.create({model: 'fake:m', messages: [], stream});
    }

    expectTypeOf(streamed).returns.toEqualTypeOf<
      Promise<AsyncIterable<ChatCompletionChunk>>
    >();
    expectTypeOf(completed).returns.toEqualTypeOf<Promise<ChatCompletion>>();
    expectTypeOf(notStreamed).returns.toEqualTypeOf<Promise<ChatCompletion>>();
    expectTypeOf(either).returns.toEqualTypeOf<
      Promise<ChatCompletion | AsyncIterable<ChatCompletionChunk>>
    >();
  });

  it('moves a leading think block into the reasoning content', async () => {
    const client = new Client({
      fake: {content: '  <think>\nAdd 2 and 2.\n</think>\n\nIt is 4.'},
    });

    const response = await client.chat.completions.create({
      model: 'fake:m',
      messages: [],
    });

    expect(response.choices[0]?.message).toMatchObject({
      reasoning_content: 'Add 2 and 2.',
      content: 'It is 4.',
    });
  });

  it('keeps the reasoning that the provider returned', async () => {
    const client = new Client({
      fake: {
        content: '<think>Then check it.</think>It is 4.',
        reasoningContent: 'Add 2 and 2.',
      },
    });

    const response = await client.chat.completions.create({
      model: 'fake:m',
      messages: [],
    });

    expect(response.choices[0]?.message).toMatchObject({
      reasoning_content: 'Add 2 and 2.\n\nThen check it.',
      content: 'It is 4.',
    });
  });

  it.each(['It is 4.', '<think>No closing tag.', 'It is <think>4</think>.'])(
    'keeps content without a leading think block: %s',
    async (content) => {
      const client = new Client({fake: {content}});

      const response = await client.chat.completions.create({
        model: 'fake:m',
        messages: [],
      });

      expect(response.choices[0]?.message.content).toBe(content);
      expect(response.choices[0]?.message.reasoning_content).toBeUndefined();
    },
  );
});
