import {
  beforeEach,
  describe,
  expect,
  expectTypeOf,
  it,
  vi,
  type MockInstance,
} from 'vitest';
import * as z from 'zod';
import {Client, type Completions} from '../../src/client.js';
import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionMessage,
  ChatCompletionMessageToolCall,
  ChatCompletionTool,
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
import {responseFormat} from '../../src/utilities/structured_output.js';
import {Tool, tool} from '../../src/utilities/tooling.js';

interface Call {
  method: 'create' | 'stream';
  model: string;
  messages: readonly Message[];
  params: ProviderRequestParams | undefined;
  options: RequestOptions | undefined;
}

/** The fake providers created in the current test, oldest first. */
const instances: FakeProvider[] = [];

/**
 * Records its calls and answers with its replies, one per request, and then
 * with the content it was configured with.
 */
class FakeProvider extends Provider {
  readonly calls: Call[] = [];
  readonly content: string;
  readonly reasoningContent: string | undefined;
  readonly replies: ChatCompletionMessage[];

  constructor({
    content = 'Hello!',
    reasoningContent,
    replies = [],
  }: {
    content?: string;
    reasoningContent?: string;
    replies?: readonly ChatCompletionMessage[];
  } = {}) {
    super();
    this.content = content;
    this.reasoningContent = reasoningContent;
    this.replies = [...replies];
    instances.push(this);
  }

  chatCompletionsCreate(
    model: string,
    messages: readonly Message[],
    params?: ProviderRequestParams,
    options?: RequestOptions,
  ): Promise<ChatCompletion> {
    this.calls.push({method: 'create', model, messages, params, options});
    const message: ChatCompletionMessage = this.replies.shift() ?? {
      role: 'assistant',
      content: this.content,
      reasoning_content: this.reasoningContent,
    };
    return Promise.resolve({
      id: 'fake',
      object: 'chat.completion',
      created: 0,
      model,
      choices: [
        {
          index: 0,
          message,
          finish_reason: message.tool_calls?.length ? 'tool_calls' : 'stop',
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

async function contentOf(client: Client, model = 'fake/m'): Promise<unknown> {
  const response = await client.chat.completions.create({model, messages: []});
  return response.choices[0]?.message.content;
}

const add = tool(({a, b}) => a + b, {
  name: 'add',
  parameters: z.object({a: z.number(), b: z.number()}),
});
const multiply = tool(({a, b}) => a * b, {
  name: 'multiply',
  parameters: z.object({a: z.number(), b: z.number()}),
});
/** A tool that Gemini runs itself, which the canonical types do not know. */
const GOOGLE_SEARCH = {googleSearch: {}} as unknown as ChatCompletionTool;

function toolCall(
  id: string,
  name: string,
  args: string,
): ChatCompletionMessageToolCall {
  return {id, type: 'function', function: {name, arguments: args}};
}

/** Returns an assistant message that only calls tools. */
function callsTools(
  ...toolCalls: ChatCompletionMessageToolCall[]
): ChatCompletionMessage {
  return {role: 'assistant', content: null, tool_calls: toolCalls};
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
      model: 'fake/fake-model',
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

  it('splits the model at the first slash', async () => {
    await contentOf(new Client(), 'fake/org/model:v1');

    expect(instances[0]?.calls[0]?.model).toBe('org/model:v1');
  });

  it.each(['fake-model', 'fake:fake-model', '/fake-model', 'fake/'])(
    'rejects the model "%s", which lacks a provider or a name',
    async (model) => {
      await expect(contentOf(new Client(), model)).rejects.toThrow(
        new TypeError(
          `Invalid model "${model}"; expected the format ` +
            '"<provider>/<model>", such as "openai/gpt-5-mini".',
        ),
      );
      expect(createProvider).not.toHaveBeenCalled();
    },
  );

  it('rejects an unsupported provider', async () => {
    await expect(contentOf(new Client(), 'nope/m')).rejects.toThrow(
      /^Unsupported provider "nope"; the supported providers are: .*fake, .*other/,
    );
    expect(createProvider).not.toHaveBeenCalled();
  });

  it('creates each provider once, with its configuration', async () => {
    const client = new Client({fake: {content: 'Configured.'}});

    expect(await contentOf(client, 'fake/a')).toBe('Configured.');
    await contentOf(client, 'fake/b');
    await contentOf(client, 'other/c');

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
      {model: 'fake/m', messages: []},
      options,
    );

    expect(instances[0]?.calls[0]?.options).toBe(options);
    expect(instances[0]?.calls[0]?.options?.signal).toBe(controller.signal);
  });

  it('streams the completion from the provider', async () => {
    const {signal} = new AbortController();

    const stream = await new Client().chat.completions.create(
      {model: 'fake/m', messages: [], stream: true, max_tokens: 3},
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
      return completions.create({model: 'fake/m', messages: [], stream: true});
    }
    function completed(completions: Completions) {
      return completions.create({model: 'fake/m', messages: []});
    }
    function notStreamed(completions: Completions) {
      return completions.create({model: 'fake/m', messages: [], stream: false});
    }
    function either(completions: Completions, stream: boolean) {
      return completions.create({model: 'fake/m', messages: [], stream});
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
      model: 'fake/m',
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
      model: 'fake/m',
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
        model: 'fake/m',
        messages: [],
      });

      expect(response.choices[0]?.message.content).toBe(content);
      expect(response.choices[0]?.message.reasoning_content).toBeUndefined();
    },
  );

  it('sends only the definitions of tools without max_turns', async () => {
    const replies = [callsTools(toolCall('call_1', 'add', '{"a": 1, "b": 1}'))];
    const client = new Client({fake: {replies}});

    const response = await client.chat.completions.create({
      model: 'fake/m',
      messages: [],
      tools: [add, GOOGLE_SEARCH],
    });

    expect(instances[0]?.calls).toEqual([
      {
        method: 'create',
        model: 'm',
        messages: [],
        params: {tools: [add.toJSON(), GOOGLE_SEARCH]},
        options: undefined,
      },
    ]);
    expect(instances[0]?.calls[0]?.params?.tools?.[0]).not.toBeInstanceOf(Tool);
    expect(response.choices[0]?.message).toBe(replies[0]);
    expect(response.intermediate_responses).toBeUndefined();
    expect(response.choices[0]?.intermediate_messages).toBeUndefined();
  });

  it('sends the tool definitions with stream', async () => {
    const stream = await new Client().chat.completions.create({
      model: 'fake/m',
      messages: [],
      stream: true,
      tools: [add],
    });
    await Array.fromAsync(stream);

    expect(instances[0]?.calls[0]?.params).toEqual({tools: [add.toJSON()]});
  });

  it('sends the response format to the provider', async () => {
    const format = responseFormat({
      name: 'rating',
      schema: z.object({score: z.number()}),
    });

    await new Client().chat.completions.create({
      model: 'fake/m',
      messages: [],
      response_format: format,
    });

    expect(instances[0]?.calls[0]?.params).toEqual({response_format: format});
  });

  it('runs the tool calls until the answer with max_turns', async () => {
    const replies = [
      callsTools(
        toolCall('call_1', 'add', '{"a": 2, "b": 3}'),
        toolCall('call_2', 'multiply', '{"a": 2, "b": 5}'),
      ),
    ];
    const client = new Client({fake: {content: '5 and 10.', replies}});
    const messages: Message[] = [
      {role: 'user', content: 'What are 2 + 3 and 2 * 5?'},
    ];

    const response = await client.chat.completions.create({
      model: 'fake/m',
      messages,
      tools: [add, multiply],
      max_turns: 3,
      temperature: 0,
    });

    const toolMessages: Message[] = [
      {role: 'tool', tool_call_id: 'call_1', name: 'add', content: '5'},
      {role: 'tool', tool_call_id: 'call_2', name: 'multiply', content: '10'},
    ];
    const [first, second] = instances[0]?.calls ?? [];
    expect(instances[0]?.calls).toHaveLength(2);
    expect(first?.messages).toEqual(messages);
    expect(second?.messages).toEqual([
      ...messages,
      replies[0],
      ...toolMessages,
    ]);
    expect(first?.params).toEqual({
      temperature: 0,
      tools: [add.toJSON(), multiply.toJSON()],
    });
    expect(second?.params).toEqual(first?.params);
    expect(response.choices[0]?.message.content).toBe('5 and 10.');
    expect(response.choices[0]?.intermediate_messages).toEqual([
      replies[0],
      ...toolMessages,
      response.choices[0]?.message,
    ]);
    expect(
      response.intermediate_responses?.map(
        (earlier) => earlier.choices[0]?.message,
      ),
    ).toEqual([replies[0]]);
    expect(messages).toEqual([
      {role: 'user', content: 'What are 2 + 3 and 2 * 5?'},
    ]);
  });

  it.each([1, 2, 3])(
    'stops the tool loop after max_turns %i requests',
    async (maxTurns) => {
      const reply = callsTools(toolCall('call_1', 'add', '{"a": 1, "b": 1}'));
      const client = new Client({
        fake: {replies: Array.from({length: 5}, () => reply)},
      });

      const response = await client.chat.completions.create({
        model: 'fake/m',
        messages: [],
        tools: [add],
        max_turns: maxTurns,
      });

      expect(instances[0]?.calls).toHaveLength(maxTurns);
      expect(response.choices[0]?.finish_reason).toBe('tool_calls');
      expect(response.intermediate_responses).toHaveLength(maxTurns - 1);
      expect(
        response.choices[0]?.intermediate_messages?.map(
          (message) => message.role,
        ),
      ).toEqual(
        [
          ...Array.from({length: maxTurns - 1}, () => ['assistant', 'tool']),
          ['assistant'],
        ].flat(),
      );
    },
  );

  it("runs the tool loop with a provider's own tools", async () => {
    const response = await new Client().chat.completions.create({
      model: 'fake/m',
      messages: [],
      tools: [add, GOOGLE_SEARCH],
      max_turns: 2,
    });

    expect(instances[0]?.calls[0]?.params).toEqual({
      tools: [add.toJSON(), GOOGLE_SEARCH],
    });
    expect(response.intermediate_responses).toEqual([]);
    expect(response.choices[0]?.intermediate_messages).toEqual([
      response.choices[0]?.message,
    ]);
  });

  it('rejects a call that the tool loop cannot run', async () => {
    const client = new Client({
      fake: {replies: [callsTools(toolCall('call_1', 'subtract', '{}'))]},
    });

    await expect(
      client.chat.completions.create({
        model: 'fake/m',
        messages: [],
        tools: [add],
        max_turns: 2,
      }),
    ).rejects.toThrow(
      new TypeError(
        'Cannot run tool "subtract": no function of these tools has that name.',
      ),
    );
    expect(instances[0]?.calls).toHaveLength(1);
  });

  it('ignores max_turns without tools', async () => {
    const response = await new Client().chat.completions.create({
      model: 'fake/m',
      messages: [],
      max_turns: 3,
    });

    expect(instances[0]?.calls[0]?.params).toEqual({});
    expect(response.intermediate_responses).toBeUndefined();
  });

  it('rejects stream with max_turns', async () => {
    await expect(
      new Client().chat.completions.create({
        model: 'fake/m',
        messages: [],
        stream: true,
        tools: [add],
        max_turns: 2,
      }),
    ).rejects.toThrow(
      new TypeError(
        'stream: true cannot be combined with max_turns: run the tool loop ' +
          'without streaming, or stream and run the tool calls yourself.',
      ),
    );
    expect(createProvider).not.toHaveBeenCalled();
  });

  it.each([0, -1, 1.5])(
    'rejects max_turns %s, which is not a positive integer',
    async (maxTurns) => {
      await expect(
        new Client().chat.completions.create({
          model: 'fake/m',
          messages: [],
          tools: [add],
          max_turns: maxTurns,
        }),
      ).rejects.toThrow(
        new RangeError(
          `max_turns must be a positive integer, got ${maxTurns}.`,
        ),
      );
      expect(createProvider).not.toHaveBeenCalled();
    },
  );

  it('rejects a definition without a function in the tool loop', async () => {
    const getTime: ChatCompletionTool = {
      type: 'function',
      function: {name: 'get_time'},
    };

    await expect(
      new Client().chat.completions.create({
        model: 'fake/m',
        messages: [],
        tools: [add, getTime],
        max_turns: 2,
      }),
    ).rejects.toThrow(
      new TypeError(
        'The tool loop cannot run tool "get_time", a definition without a ' +
          'function: make it with tool(), or leave out max_turns and run the ' +
          'tool calls yourself.',
      ),
    );
    expect(createProvider).not.toHaveBeenCalled();
  });

  it('rejects tools it cannot send before creating the provider', async () => {
    await expect(
      new Client().chat.completions.create({
        model: 'fake/m',
        messages: [],
        tools: [add, add],
      }),
    ).rejects.toThrow(new TypeError('More than one tool is named "add".'));
    expect(createProvider).not.toHaveBeenCalled();
  });
});
