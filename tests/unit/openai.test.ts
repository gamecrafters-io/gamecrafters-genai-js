import {APIConnectionError, OpenAIError} from 'openai';
import {afterEach, describe, expect, it, vi} from 'vitest';
import {GenAIError} from '../../src/errors.js';
import type {ChatCompletionChunk, Message} from '../../src/framework/chat.js';
import {OpenAIProvider} from '../../src/providers/openai.js';

const COMPLETION = {
  id: 'chatcmpl-1',
  object: 'chat.completion',
  created: 1700000000,
  model: 'gpt-test',
  choices: [
    {
      index: 0,
      message: {role: 'assistant', content: 'Hi!', refusal: null},
      finish_reason: 'stop',
      logprobs: null,
    },
  ],
  usage: {prompt_tokens: 5, completion_tokens: 2, total_tokens: 7},
} as const;

function sdkChunk(
  content: string | null,
  finishReason: string | null = null,
): ChatCompletionChunk {
  return {
    id: 'chatcmpl-1',
    object: 'chat.completion.chunk',
    created: 1700000000,
    model: 'gpt-test',
    choices: [{index: 0, delta: {content}, finish_reason: finishReason}],
  };
}

/** Stands in for an SDK stream, and records whether it was closed. */
class FakeStream<T> implements AsyncIterable<T> {
  closed = false;

  constructor(
    private readonly items: readonly T[],
    private readonly error?: Error,
  ) {}

  async *[Symbol.asyncIterator](): AsyncGenerator<T> {
    try {
      for (const item of this.items) {
        yield await Promise.resolve(item);
      }
      if (this.error !== undefined) {
        throw this.error;
      }
    } finally {
      this.closed = true;
    }
  }
}

/** Makes the SDK client's `chat.completions.create` resolve to `result`. */
function mockCreate(provider: OpenAIProvider, result: unknown) {
  return vi
    .spyOn(provider.client.chat.completions, 'create')
    .mockImplementation(
      // The SDK's APIPromise resolves to its result like this promise does.
      () => Promise.resolve(result) as never,
    );
}

/** Makes the SDK client's `chat.completions.create` reject with `error`. */
function mockCreateError(provider: OpenAIProvider, error: Error) {
  return vi
    .spyOn(provider.client.chat.completions, 'create')
    .mockImplementation(() => Promise.reject(error) as never);
}

function newProvider(): OpenAIProvider {
  return new OpenAIProvider({apiKey: 'test-key'});
}

afterEach(() => {
  vi.unstubAllEnvs();
});

describe('OpenAIProvider', () => {
  it('sends OpenAI messages and returns a canonical completion', async () => {
    const provider = newProvider();
    const create = mockCreate(provider, COMPLETION);
    const messages: Message[] = [
      {role: 'system', content: 'Be brief.'},
      {role: 'user', content: 'Hi', reasoning_content: null},
      {
        role: 'assistant',
        content: 'Hello.',
        reasoning_content: 'Greet back.',
      },
    ];
    const {signal} = new AbortController();

    const completion = await provider.chatCompletionsCreate(
      'gpt-test',
      messages,
      {temperature: 0.2},
      {signal, timeout: 5000},
    );

    expect(create).toHaveBeenCalledExactlyOnceWith(
      {
        model: 'gpt-test',
        messages: [
          {role: 'system', content: 'Be brief.'},
          {role: 'user', content: 'Hi'},
          {role: 'assistant', content: 'Hello.'},
        ],
        temperature: 0.2,
        stream: false,
      },
      {signal, timeout: 5000},
    );
    expect(completion).toStrictEqual(COMPLETION);
    expect(completion).not.toBe(COMPLETION);
  });

  it('sends the response format as it is', async () => {
    const provider = newProvider();
    const create = mockCreate(provider, COMPLETION);
    const responseFormat = {
      type: 'json_schema',
      json_schema: {
        name: 'answer',
        schema: {
          type: 'object',
          properties: {text: {type: 'string'}},
          required: ['text'],
          additionalProperties: false,
        },
        strict: true,
      },
    } as const;

    await provider.chatCompletionsCreate('gpt-test', [], {
      response_format: responseFormat,
    });

    expect(create.mock.calls[0]?.[0].response_format).toBe(responseFormat);
  });

  it('wraps SDK errors', async () => {
    const provider = newProvider();
    const failure = new APIConnectionError({message: 'Connection error.'});
    mockCreateError(provider, failure);

    const error: unknown = await provider
      .chatCompletionsCreate('gpt-test', [])
      .catch((error: unknown) => error);

    expect(error).toBeInstanceOf(GenAIError);
    expect(error).toMatchObject({
      message: 'The OpenAI request failed: Connection error.',
      provider: 'openai',
      cause: failure,
    });
  });

  it('throws other errors as they are', async () => {
    const provider = newProvider();
    const failure = new TypeError('Not an SDK error.');
    mockCreateError(provider, failure);

    await expect(provider.chatCompletionsCreate('gpt-test', [])).rejects.toBe(
      failure,
    );
  });

  it('streams the converted chunks and closes the SDK stream', async () => {
    const provider = newProvider();
    const stream = new FakeStream([sdkChunk('Hi'), sdkChunk('!', 'stop')]);
    const create = mockCreate(provider, stream);

    const chunks = await Array.fromAsync(
      provider.chatCompletionsCreateStream('gpt-test', [
        {role: 'user', content: 'Hi'},
      ]),
    );

    expect(chunks).toStrictEqual([sdkChunk('Hi'), sdkChunk('!', 'stop')]);
    expect(stream.closed).toBe(true);
    expect(create).toHaveBeenCalledExactlyOnceWith(
      {
        model: 'gpt-test',
        messages: [{role: 'user', content: 'Hi'}],
        stream: true,
      },
      undefined,
    );
  });

  it('closes the SDK stream when the consumer stops', async () => {
    const provider = newProvider();
    const stream = new FakeStream([sdkChunk('Hi'), sdkChunk('!', 'stop')]);
    mockCreate(provider, stream);

    for await (const chunk of provider.chatCompletionsCreateStream(
      'gpt-test',
      [],
    )) {
      expect(chunk.choices[0]?.delta.content).toBe('Hi');
      break;
    }

    expect(stream.closed).toBe(true);
  });

  it('wraps errors raised while streaming', async () => {
    const provider = newProvider();
    const failure = new OpenAIError('Stream interrupted.');
    mockCreate(provider, new FakeStream([sdkChunk('Hi')], failure));
    const contents: unknown[] = [];

    const error: unknown = await (async () => {
      for await (const chunk of provider.chatCompletionsCreateStream(
        'gpt-test',
        [],
      )) {
        contents.push(chunk.choices[0]?.delta.content);
      }
    })().catch((error: unknown) => error);

    expect(contents).toEqual(['Hi']);
    expect(error).toBeInstanceOf(GenAIError);
    expect(error).toMatchObject({
      message: 'The OpenAI request failed: Stream interrupted.',
      provider: 'openai',
      cause: failure,
    });
  });

  it('reads the API key from the environment', () => {
    vi.stubEnv('OPENAI_API_KEY', 'env-key');

    expect(new OpenAIProvider().client.apiKey).toBe('env-key');
    expect(new OpenAIProvider({apiKey: 'config-key'}).client.apiKey).toBe(
      'config-key',
    );
  });

  it('throws a GenAIError without an API key', () => {
    vi.stubEnv('OPENAI_API_KEY', undefined);
    vi.stubEnv('OPENAI_ADMIN_KEY', undefined);

    expect(() => new OpenAIProvider()).toThrow(GenAIError);
    expect(() => new OpenAIProvider()).toThrow(
      /^Could not create the OpenAI client: /,
    );
  });

  it('passes the base URL to the SDK client', () => {
    vi.stubEnv('OPENAI_BASE_URL', 'https://ignored.example.com/v1');

    const {client} = new OpenAIProvider({
      apiKey: 'test-key',
      baseURL: 'https://gateway.example.com/v1',
    });

    expect(client.baseURL).toBe('https://gateway.example.com/v1');
  });

  it('reads the base URL from OPENAI_BASE_URL', () => {
    vi.stubEnv('OPENAI_BASE_URL', 'https://gateway.example.com/v1');

    const {client} = new OpenAIProvider({apiKey: 'test-key'});

    expect(client.baseURL).toBe('https://gateway.example.com/v1');
  });
});
