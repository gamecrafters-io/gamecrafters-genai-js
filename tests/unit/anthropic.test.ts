import {AnthropicError, type Anthropic} from '@anthropic-ai/sdk';
import {afterEach, describe, expect, it, vi} from 'vitest';
import {GenAIError} from '../../src/errors.js';
import type {
  ChatCompletionTool,
  ContentPart,
  Message,
  ToolChoice,
} from '../../src/framework/chat.js';
import {
  AnthropicMessageConverter,
  AnthropicProvider,
} from '../../src/providers/anthropic.js';

const WEATHER_TOOL: ChatCompletionTool = {
  type: 'function',
  function: {
    name: 'get_weather',
    description: 'Returns the weather in a city.',
    parameters: {
      type: 'object',
      properties: {city: {type: 'string'}},
      required: ['city'],
    },
  },
};

// The fixtures below hold only the fields that the converter reads, so they
// stand in for the SDK's types through casts.

const RESPONSE = {
  id: 'msg_1',
  type: 'message',
  role: 'assistant',
  model: 'claude-test',
  content: [
    {type: 'thinking', thinking: 'Two cities.', signature: 'c2ln'},
    {type: 'text', text: 'Checking ', citations: null},
    {type: 'text', text: 'both.', citations: null},
    {
      type: 'tool_use',
      id: 'toolu_1',
      name: 'get_weather',
      input: {city: 'Paris'},
    },
    {
      type: 'tool_use',
      id: 'toolu_2',
      name: 'get_weather',
      input: {city: 'Rome'},
    },
  ],
  stop_reason: 'tool_use',
  stop_sequence: null,
  usage: {
    input_tokens: 10,
    output_tokens: 20,
    cache_read_input_tokens: 4,
    cache_creation_input_tokens: 2,
    output_tokens_details: {thinking_tokens: 7},
  },
} as unknown as Anthropic.Message;

const STREAM_EVENTS = [
  {
    type: 'message_start',
    message: {
      id: 'msg_1',
      type: 'message',
      role: 'assistant',
      model: 'claude-test',
      content: [],
      stop_reason: null,
      stop_sequence: null,
      usage: {input_tokens: 10, output_tokens: 1, cache_read_input_tokens: 4},
    },
  },
  {
    type: 'content_block_start',
    index: 0,
    content_block: {type: 'thinking', thinking: '', signature: ''},
  },
  {
    type: 'content_block_delta',
    index: 0,
    delta: {type: 'thinking_delta', thinking: 'Use the tool.'},
  },
  {
    type: 'content_block_delta',
    index: 0,
    delta: {type: 'signature_delta', signature: 'c2ln'},
  },
  {type: 'content_block_stop', index: 0},
  {
    type: 'content_block_start',
    index: 1,
    content_block: {type: 'text', text: ''},
  },
  {
    type: 'content_block_delta',
    index: 1,
    delta: {type: 'text_delta', text: 'Checking.'},
  },
  {type: 'content_block_stop', index: 1},
  {
    type: 'content_block_start',
    index: 2,
    content_block: {
      type: 'tool_use',
      id: 'toolu_1',
      name: 'get_weather',
      input: {},
    },
  },
  {
    type: 'content_block_delta',
    index: 2,
    delta: {type: 'input_json_delta', partial_json: '{"city": '},
  },
  {
    type: 'content_block_delta',
    index: 2,
    delta: {type: 'input_json_delta', partial_json: '"Paris"}'},
  },
  {type: 'content_block_stop', index: 2},
  {
    type: 'message_delta',
    delta: {stop_reason: 'tool_use', stop_sequence: null},
    usage: {output_tokens: 12},
  },
  {type: 'message_stop'},
] as unknown as Anthropic.RawMessageStreamEvent[];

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

function newProvider(): AnthropicProvider {
  return new AnthropicProvider({apiKey: 'test-key'});
}

afterEach(() => {
  vi.unstubAllEnvs();
});

describe('AnthropicMessageConverter', () => {
  const converter = new AnthropicMessageConverter();

  it('collects every system prompt', () => {
    const messages: Message[] = [
      {role: 'system', content: 'Be brief.'},
      {role: 'user', content: 'Hi'},
      {role: 'developer', content: [{type: 'text', text: 'Answer in French.'}]},
      {role: 'system', content: ''},
    ];
    const before = structuredClone(messages);

    const request = converter.convertRequest(messages);

    expect(request).toStrictEqual({
      system: 'Be brief.\n\nAnswer in French.',
      messages: [{role: 'user', content: 'Hi'}],
    });
    expect(messages).toStrictEqual(before);
  });

  it('leaves out the system prompt without system messages', () => {
    expect(
      converter.convertRequest([{role: 'user', content: 'Hi'}]).system,
    ).toBeUndefined();
  });

  it('merges the results of parallel tool calls', () => {
    const {messages} = converter.convertRequest([
      {role: 'user', content: 'Weather in Paris and Rome?'},
      {
        role: 'assistant',
        content: 'Checking.',
        tool_calls: [
          {
            id: 'call_1',
            type: 'function',
            function: {name: 'get_weather', arguments: '{"city": "Paris"}'},
          },
          {
            id: 'call_2',
            type: 'function',
            function: {name: 'get_weather', arguments: '{"city": "Rome"}'},
          },
        ],
      },
      {role: 'tool', tool_call_id: 'call_1', content: '"Sunny"'},
      {
        role: 'tool',
        tool_call_id: 'call_2',
        content: [{type: 'text', text: '"Rainy"'}],
      },
      {role: 'user', content: 'Thanks.'},
    ]);

    expect(messages).toStrictEqual([
      {role: 'user', content: 'Weather in Paris and Rome?'},
      {
        role: 'assistant',
        content: [
          {type: 'text', text: 'Checking.'},
          {
            type: 'tool_use',
            id: 'call_1',
            name: 'get_weather',
            input: {city: 'Paris'},
          },
          {
            type: 'tool_use',
            id: 'call_2',
            name: 'get_weather',
            input: {city: 'Rome'},
          },
        ],
      },
      {
        role: 'user',
        content: [
          {type: 'tool_result', tool_use_id: 'call_1', content: '"Sunny"'},
          {type: 'tool_result', tool_use_id: 'call_2', content: '"Rainy"'},
          {type: 'text', text: 'Thanks.'},
        ],
      },
    ]);
  });

  it('converts images', () => {
    const {messages} = converter.convertRequest([
      {
        role: 'user',
        content: [
          {type: 'text', text: 'Compare these.'},
          {
            type: 'image_url',
            image_url: {url: 'data:image/png;base64,iVBORw0K'},
          },
          {
            type: 'image_url',
            image_url: {url: 'https://example.com/cat.jpg', detail: 'low'},
          },
        ],
      },
    ]);

    expect(messages).toStrictEqual([
      {
        role: 'user',
        content: [
          {type: 'text', text: 'Compare these.'},
          {
            type: 'image',
            source: {type: 'base64', media_type: 'image/png', data: 'iVBORw0K'},
          },
          {
            type: 'image',
            source: {type: 'url', url: 'https://example.com/cat.jpg'},
          },
        ],
      },
    ]);
  });

  it.each([
    [
      {type: 'image_url', image_url: {url: 'ftp://example.com/cat.jpg'}},
      'Unsupported image URL for Anthropic: expected a base64 data URL or ' +
        'an http(s) URL, got "ftp://example.com/cat.jpg".',
    ],
    [
      {type: 'input_audio', input_audio: {data: '', format: 'wav'}},
      'Unsupported content part type for Anthropic: "input_audio".',
    ],
  ])('rejects the content part %j', (part, message) => {
    const content = [part as unknown as ContentPart];

    expect(() => converter.convertRequest([{role: 'user', content}])).toThrow(
      new TypeError(message),
    );
  });

  it('rejects a tool message without its tool call ID', () => {
    expect(() =>
      converter.convertRequest([{role: 'tool', content: '"Sunny"'}]),
    ).toThrow(
      new TypeError('A tool message needs the tool_call_id it answers.'),
    );
  });

  it('defaults max_tokens and maps stop', () => {
    expect(
      converter.convertParameters({stop: 'END', temperature: null, top_k: 5}),
    ).toStrictEqual({max_tokens: 4096, stop_sequences: ['END'], top_k: 5});
    expect(
      converter.convertParameters({
        max_completion_tokens: 100,
        stop: ['A', 'B'],
      }),
    ).toStrictEqual({max_tokens: 100, stop_sequences: ['A', 'B']});
    expect(
      converter.convertParameters({max_tokens: 50, max_completion_tokens: 100}),
    ).toStrictEqual({max_tokens: 50});
  });

  it('converts tools and tool_choice', () => {
    const serverTool = {
      type: 'web_search_20250305',
      name: 'web_search',
      max_uses: 3,
    };

    const request = converter.convertParameters({
      tools: [
        WEATHER_TOOL,
        {type: 'function', function: {name: 'get_time'}},
        serverTool as unknown as ChatCompletionTool,
      ],
      tool_choice: {type: 'function', function: {name: 'get_weather'}},
      parallel_tool_calls: false,
    });

    expect(request).toStrictEqual({
      max_tokens: 4096,
      tools: [
        {
          name: 'get_weather',
          input_schema: WEATHER_TOOL.function.parameters,
          description: 'Returns the weather in a city.',
        },
        {name: 'get_time', input_schema: {type: 'object', properties: {}}},
        serverTool,
      ],
      tool_choice: {
        type: 'tool',
        name: 'get_weather',
        disable_parallel_tool_use: true,
      },
    });
  });

  it.each([
    ['auto', undefined, {type: 'auto'}],
    ['required', undefined, {type: 'any'}],
    ['none', undefined, {type: 'none'}],
    ['none', false, {type: 'none'}],
    [undefined, false, {type: 'auto', disable_parallel_tool_use: true}],
    ['required', false, {type: 'any', disable_parallel_tool_use: true}],
    [{type: 'any'}, undefined, {type: 'any'}],
  ])(
    'maps tool_choice %j with parallel_tool_calls %j',
    (toolChoice, parallelToolCalls, expected) => {
      const request = converter.convertParameters({
        tool_choice: toolChoice as ToolChoice | undefined,
        parallel_tool_calls: parallelToolCalls,
      });

      expect(request.tool_choice).toStrictEqual(expected);
    },
  );

  it('rejects an unknown tool_choice', () => {
    expect(() =>
      converter.convertParameters({
        tool_choice: 'sometimes' as ToolChoice,
      }),
    ).toThrow(
      new TypeError(
        'Unsupported tool_choice "sometimes"; expected "auto", "required", ' +
          '"none", or a function.',
      ),
    );
  });

  it('makes a json_schema response format the output format', () => {
    const schema = {
      type: 'object',
      properties: {
        score: {type: 'integer', minimum: 1, maximum: 5},
        reason: {type: 'string', description: 'Why.'},
      },
      required: ['score', 'reason'],
      additionalProperties: false,
    };

    const request = converter.convertParameters({
      response_format: {
        type: 'json_schema',
        json_schema: {name: 'rating', schema, strict: true},
      },
      output_config: {effort: 'low'},
    });

    expect(request).toStrictEqual({
      max_tokens: 4096,
      output_config: {
        effort: 'low',
        format: {
          type: 'json_schema',
          schema: {
            type: 'object',
            properties: {
              score: {
                type: 'integer',
                description: '{minimum: 1, maximum: 5}',
              },
              reason: {type: 'string', description: 'Why.'},
            },
            additionalProperties: false,
            required: ['score', 'reason'],
          },
        },
      },
    });
    expect(schema.properties.score).not.toHaveProperty('description');
  });

  it('keeps the format of output_config', () => {
    const format = {type: 'json_schema', schema: {type: 'string'}};

    const request = converter.convertParameters({
      response_format: {
        type: 'json_schema',
        json_schema: {name: 'a', schema: {type: 'integer'}},
      },
      output_config: {format},
    });

    expect(request.output_config).toStrictEqual({format});
  });

  it('leaves out a text response format', () => {
    expect(
      converter.convertParameters({response_format: {type: 'text'}}),
    ).toStrictEqual({max_tokens: 4096});
  });

  it.each([
    [
      {type: 'json_object'},
      'Unsupported response_format type "json_object" for Anthropic; ' +
        'expected "text" or "json_schema".',
    ],
    [
      {type: 'json_schema', json_schema: {name: 'a'}},
      'A json_schema response_format needs a schema for Anthropic.',
    ],
    [
      {
        type: 'json_schema',
        json_schema: {name: 'a', schema: {description: 'Anything.'}},
      },
      'Cannot convert the response_format schema for Anthropic: JSON schema ' +
        'must have a type defined if anyOf/oneOf/allOf/enum/const are not used',
    ],
  ] as const)('rejects the response format %o', (responseFormat, message) => {
    expect(() =>
      converter.convertParameters({response_format: responseFormat}),
    ).toThrow(new TypeError(message));
  });

  it('returns the text, reasoning, and parallel tool calls', () => {
    expect(converter.convertResponse(RESPONSE)).toStrictEqual({
      id: 'msg_1',
      object: 'chat.completion',
      created: expect.any(Number) as number,
      model: 'claude-test',
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: 'Checking both.',
            reasoning_content: 'Two cities.',
            tool_calls: [
              {
                id: 'toolu_1',
                type: 'function',
                function: {name: 'get_weather', arguments: '{"city":"Paris"}'},
              },
              {
                id: 'toolu_2',
                type: 'function',
                function: {name: 'get_weather', arguments: '{"city":"Rome"}'},
              },
            ],
          },
          finish_reason: 'tool_calls',
        },
      ],
      usage: {
        prompt_tokens: 16,
        completion_tokens: 20,
        total_tokens: 36,
        prompt_tokens_details: {cached_tokens: 4},
        completion_tokens_details: {reasoning_tokens: 7},
      },
    });
  });

  it.each([
    ['end_turn', 'stop'],
    ['stop_sequence', 'stop'],
    ['pause_turn', 'stop'],
    ['max_tokens', 'length'],
    ['model_context_window_exceeded', 'length'],
    ['tool_use', 'tool_calls'],
    ['refusal', 'content_filter'],
    ['a_new_reason', 'stop'],
    [null, null],
  ])('maps the stop reason %j to %j', (stopReason, finishReason) => {
    const response = {
      ...RESPONSE,
      content: [],
      stop_reason: stopReason,
    } as unknown as Anthropic.Message;

    expect(converter.convertResponse(response).choices[0]?.finish_reason).toBe(
      finishReason,
    );
  });

  it('assembles the stream', async () => {
    const chunks = await Array.fromAsync(
      converter.convertStream(new FakeStream(STREAM_EVENTS)),
    );

    expect(chunks.map((chunk) => chunk.choices[0]?.delta)).toStrictEqual([
      {role: 'assistant'},
      {reasoning_content: 'Use the tool.'},
      {content: 'Checking.'},
      {
        tool_calls: [
          {
            index: 0,
            id: 'toolu_1',
            type: 'function',
            function: {name: 'get_weather', arguments: ''},
          },
        ],
      },
      {tool_calls: [{index: 0, function: {arguments: '{"city": '}}]},
      {tool_calls: [{index: 0, function: {arguments: '"Paris"}'}}]},
      {},
    ]);
    expect(new Set(chunks.map(({id, model}) => `${id} ${model}`))).toEqual(
      new Set(['msg_1 claude-test']),
    );
    expect(chunks.at(-1)).toMatchObject({
      choices: [{finish_reason: 'tool_calls'}],
      usage: {
        prompt_tokens: 14,
        completion_tokens: 12,
        prompt_tokens_details: {cached_tokens: 4},
      },
    });
  });
});

describe('AnthropicProvider', () => {
  it('sends the converted request', async () => {
    const provider = newProvider();
    const create = vi
      .spyOn(provider.client.messages, 'create')
      .mockImplementation(() => Promise.resolve(RESPONSE) as never);
    const {signal} = new AbortController();

    const completion = await provider.chatCompletionsCreate(
      'claude-test',
      [
        {role: 'system', content: 'Be brief.'},
        {role: 'user', content: 'Hi'},
      ],
      {temperature: 0.5},
      {signal},
    );

    expect(create).toHaveBeenCalledExactlyOnceWith(
      {
        max_tokens: 4096,
        temperature: 0.5,
        model: 'claude-test',
        messages: [{role: 'user', content: 'Hi'}],
        system: 'Be brief.',
        stream: false,
      },
      {signal},
    );
    expect(completion.choices[0]?.message.content).toBe('Checking both.');
  });

  it('sends the response format as the output format', async () => {
    const provider = newProvider();
    const create = vi
      .spyOn(provider.client.messages, 'create')
      .mockImplementation(() => Promise.resolve(RESPONSE) as never);

    await provider.chatCompletionsCreate(
      'claude-test',
      [{role: 'user', content: 'Name a city.'}],
      {
        response_format: {
          type: 'json_schema',
          json_schema: {name: 'city', schema: {type: 'string'}},
        },
      },
    );

    const request = create.mock.calls[0]?.[0];
    expect(request?.output_config).toStrictEqual({
      format: {type: 'json_schema', schema: {type: 'string'}},
    });
    expect(request).not.toHaveProperty('response_format');
  });

  it('wraps SDK errors', async () => {
    const provider = newProvider();
    const failure = new AnthropicError('Overloaded.');
    vi.spyOn(provider.client.messages, 'create').mockImplementation(
      () => Promise.reject(failure) as never,
    );

    const error: unknown = await provider
      .chatCompletionsCreate('claude-test', [{role: 'user', content: 'Hi'}])
      .catch((error: unknown) => error);

    expect(error).toBeInstanceOf(GenAIError);
    expect(error).toMatchObject({
      message: 'The Anthropic request failed: Overloaded.',
      provider: 'anthropic',
      cause: failure,
    });
  });

  it('streams the converted events and closes the SDK stream', async () => {
    const provider = newProvider();
    const stream = new FakeStream(STREAM_EVENTS);
    const create = vi
      .spyOn(provider.client.messages, 'create')
      .mockImplementation(() => Promise.resolve(stream) as never);

    const chunks = await Array.fromAsync(
      provider.chatCompletionsCreateStream('claude-test', [
        {role: 'user', content: 'Weather in Paris?'},
      ]),
    );

    expect(chunks).toHaveLength(7);
    expect(stream.closed).toBe(true);
    expect(create).toHaveBeenCalledExactlyOnceWith(
      {
        max_tokens: 4096,
        model: 'claude-test',
        messages: [{role: 'user', content: 'Weather in Paris?'}],
        stream: true,
      },
      undefined,
    );
  });

  it('wraps errors raised while streaming', async () => {
    const provider = newProvider();
    const failure = new AnthropicError('Connection reset.');
    vi.spyOn(provider.client.messages, 'create').mockImplementation(
      () =>
        Promise.resolve(
          new FakeStream(STREAM_EVENTS.slice(0, 1), failure),
        ) as never,
    );
    const deltas: unknown[] = [];

    const error: unknown = await (async () => {
      for await (const chunk of provider.chatCompletionsCreateStream(
        'claude-test',
        [{role: 'user', content: 'Hi'}],
      )) {
        deltas.push(chunk.choices[0]?.delta);
      }
    })().catch((error: unknown) => error);

    expect(deltas).toEqual([{role: 'assistant'}]);
    expect(error).toBeInstanceOf(GenAIError);
    expect(error).toMatchObject({
      message: 'The Anthropic request failed: Connection reset.',
      provider: 'anthropic',
      cause: failure,
    });
  });

  it('passes the base URL to the SDK client', () => {
    vi.stubEnv('ANTHROPIC_BASE_URL', 'https://ignored.example.com');

    const {client} = new AnthropicProvider({
      apiKey: 'test-key',
      baseURL: 'https://gateway.example.com',
    });

    expect(client.baseURL).toBe('https://gateway.example.com');
  });

  it('reads the base URL from ANTHROPIC_BASE_URL', () => {
    vi.stubEnv('ANTHROPIC_BASE_URL', 'https://gateway.example.com');

    const {client} = new AnthropicProvider({apiKey: 'test-key'});

    expect(client.baseURL).toBe('https://gateway.example.com');
  });
});
