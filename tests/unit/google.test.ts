import {
  ApiError,
  BlockedReason,
  FinishReason,
  FunctionCallingConfigMode,
  GenerateContentResponse,
} from '@google/genai';
import {afterEach, describe, expect, it, vi, type Mock} from 'vitest';
import {GenAIError} from '../../src/errors.js';
import type {
  ChatCompletionTool,
  ContentPart,
  Message,
  ResponseFormat,
  ToolChoice,
} from '../../src/framework/chat.js';
import {
  GoogleMessageConverter,
  GoogleProvider,
} from '../../src/providers/google.js';

/** Returns a Gemini response with the given fields. */
function geminiResponse(
  fields: Partial<GenerateContentResponse>,
): GenerateContentResponse {
  return Object.assign(new GenerateContentResponse(), fields);
}

const WEATHER_TOOL: ChatCompletionTool = {
  type: 'function',
  function: {
    name: 'get_weather',
    description: 'Returns the weather in a city.',
    parameters: {
      $schema: 'https://json-schema.org/draft/2020-12/schema',
      type: 'object',
      properties: {
        city: {type: 'string', description: 'The city.'},
        days: {
          type: 'array',
          items: {
            type: 'object',
            properties: {date: {type: 'string', format: 'date'}},
            additionalProperties: false,
          },
        },
        units: {
          anyOf: [
            {type: 'string', enum: ['celsius', 'fahrenheit']},
            {type: 'null', additionalProperties: false},
          ],
        },
      },
      required: ['city'],
      additionalProperties: false,
    },
  },
};

const RESPONSE = geminiResponse({
  responseId: 'resp_1',
  modelVersion: 'gemini-test-001',
  createTime: '2026-12-06T12:00:00.500Z',
  candidates: [
    {
      index: 0,
      content: {
        role: 'model',
        parts: [
          {text: 'Two cities.', thought: true},
          {text: 'Checking '},
          {text: 'both.'},
          {
            functionCall: {name: 'get_weather', args: {city: 'Paris'}},
            thoughtSignature: 'c2lnbmF0dXJl',
          },
          {
            functionCall: {
              id: 'fc_2',
              name: 'get_weather',
              args: {city: 'Rome'},
            },
          },
        ],
      },
      finishReason: FinishReason.STOP,
    },
  ],
  usageMetadata: {
    promptTokenCount: 10,
    toolUsePromptTokenCount: 2,
    candidatesTokenCount: 20,
    thoughtsTokenCount: 7,
    cachedContentTokenCount: 4,
    totalTokenCount: 39,
  },
});

const STREAM_RESPONSES = [
  geminiResponse({
    responseId: 'resp_1',
    modelVersion: 'gemini-test-001',
    candidates: [
      {
        content: {
          role: 'model',
          parts: [{text: 'Use the tool.', thought: true}],
        },
      },
    ],
  }),
  geminiResponse({
    responseId: 'resp_1',
    candidates: [{content: {role: 'model', parts: [{text: 'Checking.'}]}}],
  }),
  geminiResponse({
    responseId: 'resp_1',
    candidates: [
      {
        content: {
          role: 'model',
          parts: [
            {
              functionCall: {name: 'get_weather', args: {city: 'Paris'}},
              thoughtSignature: 'c2ln',
            },
            {functionCall: {name: 'get_weather', args: {city: 'Rome'}}},
          ],
        },
      },
    ],
  }),
  geminiResponse({
    responseId: 'resp_1',
    candidates: [
      {
        content: {
          role: 'model',
          parts: [{functionCall: {id: 'fc_3', name: 'get_time', args: {}}}],
        },
      },
    ],
  }),
  geminiResponse({
    responseId: 'resp_1',
    candidates: [
      {
        content: {role: 'model', parts: [{text: ''}]},
        finishReason: FinishReason.STOP,
      },
    ],
    usageMetadata: {
      promptTokenCount: 10,
      candidatesTokenCount: 12,
      thoughtsTokenCount: 3,
      totalTokenCount: 25,
    },
  }),
];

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

function newProvider(): GoogleProvider {
  return new GoogleProvider({apiKey: 'test-key'});
}

/** Removes the environment variables that the SDK takes its settings from. */
function stubGoogleEnv(): void {
  for (const name of [
    'GEMINI_API_KEY',
    'GOOGLE_API_KEY',
    'GOOGLE_GENAI_USE_ENTERPRISE',
    'GOOGLE_GENAI_USE_VERTEXAI',
  ]) {
    vi.stubEnv(name, undefined);
  }
}

/** Returns a `fetch` that answers every request with the text "Hi!". */
function fakeGoogleFetch(): Mock<typeof fetch> {
  return vi.fn<typeof fetch>(() =>
    Promise.resolve(
      Response.json({
        candidates: [
          {
            content: {role: 'model', parts: [{text: 'Hi!'}]},
            finishReason: 'STOP',
          },
        ],
      }),
    ),
  );
}

afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe('GoogleMessageConverter', () => {
  const converter = new GoogleMessageConverter();

  it('builds the system instruction and the contents', () => {
    const messages: Message[] = [
      {role: 'system', content: 'Be brief.'},
      {role: 'user', content: 'Hi'},
      {role: 'developer', content: [{type: 'text', text: 'Answer in French.'}]},
      {role: 'user', content: [{type: 'text', text: 'Weather?'}]},
      {role: 'assistant', content: 'Let me check.'},
      {role: 'user', content: ''},
    ];
    const before = structuredClone(messages);

    const request = converter.convertRequest(messages);

    expect(request).toStrictEqual({
      systemInstruction: 'Be brief.\n\nAnswer in French.',
      contents: [
        {role: 'user', parts: [{text: 'Hi'}, {text: 'Weather?'}]},
        {role: 'model', parts: [{text: 'Let me check.'}]},
      ],
    });
    expect(messages).toStrictEqual(before);
  });

  it('leaves out the system instruction without system messages', () => {
    expect(
      converter.convertRequest([{role: 'user', content: 'Hi'}])
        .systemInstruction,
    ).toBeUndefined();
  });

  it('merges the results of parallel tool calls and keeps signatures', () => {
    const {contents} = converter.convertRequest([
      {role: 'user', content: 'Weather in Paris and Rome?'},
      {
        role: 'assistant',
        content: null,
        tool_calls: [
          {
            id: 'call_0',
            type: 'function',
            function: {name: 'get_weather', arguments: '{"city": "Paris"}'},
            extra_content: {google: {thought_signature: 'c2ln'}},
          },
          {
            id: 'call_1',
            type: 'function',
            function: {name: 'get_weather', arguments: '{"city": "Rome"}'},
          },
        ],
      },
      {role: 'tool', tool_call_id: 'call_0', content: '{"forecast": "sunny"}'},
      {role: 'tool', tool_call_id: 'call_1', content: 'Rainy'},
    ]);

    expect(contents).toStrictEqual([
      {role: 'user', parts: [{text: 'Weather in Paris and Rome?'}]},
      {
        role: 'model',
        parts: [
          {
            functionCall: {name: 'get_weather', args: {city: 'Paris'}},
            thoughtSignature: 'c2ln',
          },
          {functionCall: {name: 'get_weather', args: {city: 'Rome'}}},
        ],
      },
      {
        role: 'user',
        parts: [
          {
            functionResponse: {
              name: 'get_weather',
              response: {forecast: 'sunny'},
            },
          },
          {
            functionResponse: {
              name: 'get_weather',
              response: {output: 'Rainy'},
            },
          },
        ],
      },
    ]);
  });

  it('names the response to an unknown call by the tool message', () => {
    const {contents} = converter.convertRequest([
      {
        role: 'tool',
        tool_call_id: 'call_9',
        name: 'get_time',
        content: '12:00',
      },
      {role: 'tool', tool_call_id: 'call_10', content: '[1, 2]'},
    ]);

    expect(contents).toStrictEqual([
      {
        role: 'user',
        parts: [
          {functionResponse: {name: 'get_time', response: {output: '12:00'}}},
          {functionResponse: {name: 'call_10', response: {output: [1, 2]}}},
        ],
      },
    ]);
  });

  it('rejects a tool message without its tool call ID', () => {
    expect(() =>
      converter.convertRequest([{role: 'tool', content: '"Sunny"'}]),
    ).toThrow(
      new TypeError('A tool message needs the tool_call_id it answers.'),
    );
  });

  it('converts images', () => {
    const {contents} = converter.convertRequest([
      {
        role: 'user',
        content: [
          {type: 'text', text: 'Compare these.'},
          {
            type: 'image_url',
            image_url: {url: 'data:image/png;base64,iVBORw0K'},
          },
          {type: 'image_url', image_url: {url: 'https://example.com/cat.JPG'}},
          {
            type: 'image_url',
            image_url: {url: 'https://example.com/dog.webp?size=large#top'},
          },
        ],
      },
    ]);

    expect(contents).toStrictEqual([
      {
        role: 'user',
        parts: [
          {text: 'Compare these.'},
          {inlineData: {mimeType: 'image/png', data: 'iVBORw0K'}},
          {
            fileData: {
              fileUri: 'https://example.com/cat.JPG',
              mimeType: 'image/jpeg',
            },
          },
          {
            fileData: {
              fileUri: 'https://example.com/dog.webp?size=large#top',
              mimeType: 'image/webp',
            },
          },
        ],
      },
    ]);
  });

  it.each([
    [
      {type: 'image_url', image_url: {url: 'https://example.com/cat'}},
      'Cannot tell the media type of the image URL ' +
        '"https://example.com/cat" for Google: use a base64 data URL or a ' +
        'URL with an image file extension.',
    ],
    [
      {type: 'input_audio', input_audio: {data: '', format: 'wav'}},
      'Unsupported content part type for Google: "input_audio".',
    ],
  ])('rejects the content part %j', (part, message) => {
    const content = [part as unknown as ContentPart];

    expect(() => converter.convertRequest([{role: 'user', content}])).toThrow(
      new TypeError(message),
    );
  });

  it('maps OpenAI parameters and prunes the schemas', () => {
    const config = converter.convertParameters({
      max_tokens: 100,
      stop: 'END',
      temperature: 0.2,
      top_p: 0.9,
      presence_penalty: null,
      response_mime_type: 'application/json',
      thinkingConfig: {thinkingBudget: 0},
      tools: [
        WEATHER_TOOL,
        {type: 'function', function: {name: 'get_time', parameters: {}}},
        {googleSearch: {}} as unknown as ChatCompletionTool,
      ],
    });

    expect(config).toStrictEqual({
      temperature: 0.2,
      topP: 0.9,
      responseMimeType: 'application/json',
      thinkingConfig: {thinkingBudget: 0},
      maxOutputTokens: 100,
      stopSequences: ['END'],
      tools: [
        {
          functionDeclarations: [
            {
              name: 'get_weather',
              description: 'Returns the weather in a city.',
              parameters: {
                type: 'object',
                properties: {
                  city: {type: 'string', description: 'The city.'},
                  days: {
                    type: 'array',
                    items: {
                      type: 'object',
                      properties: {date: {type: 'string', format: 'date'}},
                    },
                  },
                  units: {
                    anyOf: [
                      {type: 'string', enum: ['celsius', 'fahrenheit']},
                      {type: 'null'},
                    ],
                  },
                },
                required: ['city'],
              },
            },
            {name: 'get_time'},
          ],
        },
        {googleSearch: {}},
      ],
    });
  });

  it('takes max_completion_tokens over max_tokens', () => {
    expect(
      converter.convertParameters({
        max_tokens: 50,
        max_completion_tokens: 100,
        stop: ['A', 'B'],
      }),
    ).toStrictEqual({maxOutputTokens: 100, stopSequences: ['A', 'B']});
    expect(
      converter.convertParameters({max_tokens: 50, max_output_tokens: 10}),
    ).toStrictEqual({maxOutputTokens: 10});
  });

  it.each([
    ['auto', {mode: FunctionCallingConfigMode.AUTO}],
    ['required', {mode: FunctionCallingConfigMode.ANY}],
    ['none', {mode: FunctionCallingConfigMode.NONE}],
    [
      {type: 'function', function: {name: 'get_weather'}},
      {
        mode: FunctionCallingConfigMode.ANY,
        allowedFunctionNames: ['get_weather'],
      },
    ],
  ] as const)('maps tool_choice %j', (toolChoice, functionCallingConfig) => {
    expect(
      converter.convertParameters({tool_choice: toolChoice}).toolConfig,
    ).toStrictEqual({functionCallingConfig});
  });

  it('rejects an unknown tool_choice', () => {
    expect(() =>
      converter.convertParameters({tool_choice: 'sometimes' as ToolChoice}),
    ).toThrow(
      new TypeError(
        'Unsupported tool_choice "sometimes"; expected "auto", "required", ' +
          '"none", or a function.',
      ),
    );
  });

  it('makes a json_schema response format the response schema', () => {
    const schema = {
      $defs: {Step: {type: 'object', properties: {}}},
      type: 'object',
      properties: {steps: {type: 'array', items: {$ref: '#/$defs/Step'}}},
      required: ['steps'],
      additionalProperties: false,
    };

    expect(
      converter.convertParameters({
        response_format: {
          type: 'json_schema',
          json_schema: {name: 'plan', schema},
        },
      }),
    ).toStrictEqual({
      responseMimeType: 'application/json',
      responseJsonSchema: schema,
    });
  });

  it.each([
    [{type: 'text'}, {}],
    [{type: 'json_object'}, {responseMimeType: 'application/json'}],
    [
      {type: 'json_schema', json_schema: {name: 'a'}},
      {responseMimeType: 'application/json'},
    ],
  ] as const)('maps the response format %j', (responseFormat, config) => {
    expect(
      converter.convertParameters({response_format: responseFormat}),
    ).toStrictEqual(config);
  });

  it('keeps the response fields that the parameters give', () => {
    expect(
      converter.convertParameters({
        response_format: {
          type: 'json_schema',
          json_schema: {name: 'a', schema: {type: 'integer'}},
        },
        response_mime_type: 'text/x.enum',
        response_json_schema: {type: 'string', enum: ['a', 'b']},
      }),
    ).toStrictEqual({
      responseMimeType: 'text/x.enum',
      responseJsonSchema: {type: 'string', enum: ['a', 'b']},
    });
  });

  it('rejects an unknown response format', () => {
    expect(() =>
      converter.convertParameters({
        response_format: {type: 'yaml'} as unknown as ResponseFormat,
      }),
    ).toThrow(
      new TypeError(
        'Unsupported response_format type "yaml" for Google; expected ' +
          '"text", "json_object", or "json_schema".',
      ),
    );
  });

  it('maps the parts, tool calls, and usage of a response', () => {
    expect(converter.convertResponse(RESPONSE, 'gemini-test')).toStrictEqual({
      id: 'resp_1',
      object: 'chat.completion',
      created: Date.UTC(2026, 11, 6, 12) / 1000,
      model: 'gemini-test-001',
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: 'Checking both.',
            reasoning_content: 'Two cities.',
            tool_calls: [
              {
                id: 'call_0',
                type: 'function',
                function: {name: 'get_weather', arguments: '{"city":"Paris"}'},
                extra_content: {google: {thought_signature: 'c2lnbmF0dXJl'}},
              },
              {
                id: 'fc_2',
                type: 'function',
                function: {name: 'get_weather', arguments: '{"city":"Rome"}'},
              },
            ],
          },
          finish_reason: 'tool_calls',
        },
      ],
      usage: {
        prompt_tokens: 12,
        completion_tokens: 27,
        total_tokens: 39,
        prompt_tokens_details: {cached_tokens: 4},
        completion_tokens_details: {reasoning_tokens: 7},
      },
    });
  });

  it('sends converted tool calls back with their signatures', () => {
    const {message} = converter.convertResponse(RESPONSE, 'gemini-test')
      .choices[0];

    const {contents} = converter.convertRequest([
      {role: 'user', content: 'Weather in Paris and Rome?'},
      message,
      {role: 'tool', tool_call_id: 'call_0', content: '"Sunny"'},
      {role: 'tool', tool_call_id: 'fc_2', content: '"Rainy"'},
    ]);

    expect(contents.slice(1)).toStrictEqual([
      {
        role: 'model',
        parts: [
          {text: 'Checking both.'},
          {
            functionCall: {name: 'get_weather', args: {city: 'Paris'}},
            thoughtSignature: 'c2lnbmF0dXJl',
          },
          {functionCall: {name: 'get_weather', args: {city: 'Rome'}}},
        ],
      },
      {
        role: 'user',
        parts: [
          {
            functionResponse: {
              name: 'get_weather',
              response: {output: 'Sunny'},
            },
          },
          {
            functionResponse: {
              name: 'get_weather',
              response: {output: 'Rainy'},
            },
          },
        ],
      },
    ]);
  });

  it.each([
    [FinishReason.STOP, 'stop'],
    [FinishReason.MAX_TOKENS, 'length'],
    [FinishReason.SAFETY, 'content_filter'],
    [FinishReason.RECITATION, 'content_filter'],
    [FinishReason.BLOCKLIST, 'content_filter'],
    [FinishReason.PROHIBITED_CONTENT, 'content_filter'],
    [FinishReason.SPII, 'content_filter'],
    [FinishReason.IMAGE_SAFETY, 'content_filter'],
    [FinishReason.MALFORMED_FUNCTION_CALL, 'malformed_function_call'],
    [undefined, null],
  ])('maps the finish reason %j to %j', (reason, finishReason) => {
    const response = geminiResponse({
      candidates: [{content: {parts: [{text: 'Hi'}]}, finishReason: reason}],
    });

    expect(
      converter.convertResponse(response, 'gemini-test').choices[0]
        ?.finish_reason,
    ).toBe(finishReason);
  });

  it.each([
    [{blockReason: BlockedReason.SAFETY}, 'content_filter'],
    [undefined, null],
  ])(
    'gives a response without candidates one empty choice (%j)',
    (promptFeedback, finishReason) => {
      const before = Math.floor(Date.now() / 1000);

      const completion = converter.convertResponse(
        geminiResponse({promptFeedback}),
        'gemini-test',
      );

      expect(completion).toStrictEqual({
        id: '',
        object: 'chat.completion',
        created: expect.any(Number) as number,
        model: 'gemini-test',
        choices: [
          {
            index: 0,
            message: {role: 'assistant', content: null},
            finish_reason: finishReason,
          },
        ],
      });
      expect(completion.created).toBeGreaterThanOrEqual(before);
    },
  );

  it('streams text and indexed tool calls', async () => {
    const chunks = await Array.fromAsync(
      converter.convertStream(new FakeStream(STREAM_RESPONSES), 'gemini-test'),
    );

    expect(chunks.map((chunk) => chunk.choices[0]?.delta)).toStrictEqual([
      {role: 'assistant', reasoning_content: 'Use the tool.'},
      {content: 'Checking.'},
      {
        tool_calls: [
          {
            index: 0,
            id: 'call_0',
            type: 'function',
            function: {name: 'get_weather', arguments: '{"city":"Paris"}'},
            extra_content: {google: {thought_signature: 'c2ln'}},
          },
          {
            index: 1,
            id: 'call_1',
            type: 'function',
            function: {name: 'get_weather', arguments: '{"city":"Rome"}'},
          },
        ],
      },
      {
        tool_calls: [
          {
            index: 2,
            id: 'fc_3',
            type: 'function',
            function: {name: 'get_time', arguments: '{}'},
          },
        ],
      },
      {},
    ]);
    expect(
      new Set(chunks.map(({id, model, created}) => `${id} ${model} ${created}`))
        .size,
    ).toBe(1);
    expect(chunks[0]).toMatchObject({
      id: 'resp_1',
      object: 'chat.completion.chunk',
      model: 'gemini-test-001',
    });
    expect(chunks.slice(0, -1).map((chunk) => chunk.usage)).toEqual([
      undefined,
      undefined,
      undefined,
      undefined,
    ]);
    expect(chunks.at(-1)).toMatchObject({
      choices: [{finish_reason: 'tool_calls'}],
      usage: {
        prompt_tokens: 10,
        completion_tokens: 15,
        total_tokens: 25,
        prompt_tokens_details: {cached_tokens: 0},
        completion_tokens_details: {reasoning_tokens: 3},
      },
    });
  });

  it('finishes an empty stream with the assistant role', async () => {
    const chunks = await Array.fromAsync(
      converter.convertStream(new FakeStream([]), 'gemini-test'),
    );

    expect(chunks).toStrictEqual([
      {
        id: '',
        object: 'chat.completion.chunk',
        created: expect.any(Number) as number,
        model: 'gemini-test',
        choices: [{index: 0, delta: {role: 'assistant'}, finish_reason: null}],
      },
    ]);
  });
});

describe('GoogleProvider', () => {
  it('sends the converted request', async () => {
    const provider = newProvider();
    const generateContent = vi
      .spyOn(provider.client.models, 'generateContent')
      .mockResolvedValue(RESPONSE);
    const {signal} = new AbortController();

    const completion = await provider.chatCompletionsCreate(
      'gemini-test',
      [
        {role: 'system', content: 'Be brief.'},
        {role: 'user', content: 'Hi'},
      ],
      {temperature: 0.5, max_tokens: 100},
      {signal, timeout: 5000, headers: {'X-Test': 'yes'}},
    );

    expect(generateContent).toHaveBeenCalledExactlyOnceWith({
      model: 'gemini-test',
      contents: [{role: 'user', parts: [{text: 'Hi'}]}],
      config: {
        temperature: 0.5,
        maxOutputTokens: 100,
        systemInstruction: 'Be brief.',
        abortSignal: signal,
        httpOptions: {timeout: 5000, headers: {'X-Test': 'yes'}},
      },
    });
    expect(completion.choices[0]?.message.content).toBe('Checking both.');
  });

  it('adds the request options to the HTTP options of the parameters', async () => {
    const provider = newProvider();
    const generateContent = vi
      .spyOn(provider.client.models, 'generateContent')
      .mockResolvedValue(RESPONSE);

    await provider.chatCompletionsCreate(
      'gemini-test',
      [{role: 'user', content: 'Hi'}],
      {httpOptions: {apiVersion: 'v1alpha', headers: {'X-Config': 'yes'}}},
      {headers: {'X-Test': 'yes'}},
    );

    expect(generateContent.mock.calls[0]?.[0].config?.httpOptions).toEqual({
      apiVersion: 'v1alpha',
      headers: {'X-Config': 'yes', 'X-Test': 'yes'},
    });
  });

  it('wraps API errors', async () => {
    const provider = newProvider();
    const failure = new ApiError({message: 'Quota exceeded.', status: 429});
    vi.spyOn(provider.client.models, 'generateContent').mockRejectedValue(
      failure,
    );

    const error: unknown = await provider
      .chatCompletionsCreate('gemini-test', [{role: 'user', content: 'Hi'}])
      .catch((error: unknown) => error);

    expect(error).toBeInstanceOf(GenAIError);
    expect(error).toMatchObject({
      message: 'The Google request failed: Quota exceeded.',
      provider: 'google',
      cause: failure,
    });
  });

  it('wraps the other errors of a request', async () => {
    const provider = newProvider();
    const failure = new TypeError('fetch failed');
    vi.spyOn(provider.client.models, 'generateContent').mockRejectedValue(
      failure,
    );

    await expect(
      provider.chatCompletionsCreate('gemini-test', [
        {role: 'user', content: 'Hi'},
      ]),
    ).rejects.toMatchObject({
      message: 'The Google request failed: fetch failed',
      provider: 'google',
      cause: failure,
    });
  });

  it('throws conversion errors as they are', async () => {
    const provider = newProvider();
    const generateContent = vi.spyOn(provider.client.models, 'generateContent');

    await expect(
      provider.chatCompletionsCreate('gemini-test', [
        {role: 'tool', content: '"Sunny"'},
      ]),
    ).rejects.toThrow(TypeError);
    expect(generateContent).not.toHaveBeenCalled();
  });

  it('streams the converted chunks and closes the SDK stream', async () => {
    const provider = newProvider();
    const stream = new FakeStream(STREAM_RESPONSES);
    const generateContentStream = vi
      .spyOn(provider.client.models, 'generateContentStream')
      .mockResolvedValue(stream as never);

    const chunks = await Array.fromAsync(
      provider.chatCompletionsCreateStream('gemini-test', [
        {role: 'user', content: 'Weather in Paris and Rome?'},
      ]),
    );

    expect(chunks).toHaveLength(5);
    expect(chunks.at(-1)?.usage?.total_tokens).toBe(25);
    expect(stream.closed).toBe(true);
    expect(generateContentStream).toHaveBeenCalledExactlyOnceWith({
      model: 'gemini-test',
      contents: [{role: 'user', parts: [{text: 'Weather in Paris and Rome?'}]}],
      config: {},
    });
  });

  it('closes the SDK stream when the consumer stops', async () => {
    const provider = newProvider();
    const stream = new FakeStream(STREAM_RESPONSES);
    vi.spyOn(provider.client.models, 'generateContentStream').mockResolvedValue(
      stream as never,
    );

    for await (const chunk of provider.chatCompletionsCreateStream(
      'gemini-test',
      [{role: 'user', content: 'Hi'}],
    )) {
      expect(chunk.choices[0]?.delta.reasoning_content).toBe('Use the tool.');
      break;
    }

    expect(stream.closed).toBe(true);
  });

  it('wraps errors raised while streaming', async () => {
    const provider = newProvider();
    const failure = new ApiError({message: 'Internal error.', status: 500});
    vi.spyOn(provider.client.models, 'generateContentStream').mockResolvedValue(
      new FakeStream(STREAM_RESPONSES.slice(0, 1), failure) as never,
    );
    const deltas: unknown[] = [];

    const error: unknown = await (async () => {
      for await (const chunk of provider.chatCompletionsCreateStream(
        'gemini-test',
        [{role: 'user', content: 'Hi'}],
      )) {
        deltas.push(chunk.choices[0]?.delta);
      }
    })().catch((error: unknown) => error);

    expect(deltas).toEqual([
      {role: 'assistant', reasoning_content: 'Use the tool.'},
    ]);
    expect(error).toBeInstanceOf(GenAIError);
    expect(error).toMatchObject({
      message: 'The Google request failed: Internal error.',
      provider: 'google',
      cause: failure,
    });
  });

  it('wraps the error of a failed stream request', async () => {
    const provider = newProvider();
    const failure = new ApiError({message: 'Not found.', status: 404});
    vi.spyOn(provider.client.models, 'generateContentStream').mockRejectedValue(
      failure,
    );

    await expect(
      Array.fromAsync(
        provider.chatCompletionsCreateStream('gemini-test', [
          {role: 'user', content: 'Hi'},
        ]),
      ),
    ).rejects.toMatchObject({
      message: 'The Google request failed: Not found.',
      provider: 'google',
      cause: failure,
    });
  });

  it.each(['GEMINI_API_KEY', 'GOOGLE_API_KEY'])(
    'reads the API key from %s',
    (name) => {
      stubGoogleEnv();
      vi.stubEnv(name, 'env-key');

      expect(new GoogleProvider().client.vertexai).toBe(false);
    },
  );

  it('throws a GenAIError without an API key', () => {
    stubGoogleEnv();
    // The SDK warns about the missing key before the provider throws.
    vi.spyOn(console, 'warn').mockImplementation(() => undefined);

    expect(() => new GoogleProvider()).toThrow(
      new GenAIError(
        'No Google API key: set apiKey in the provider config or the ' +
          'GOOGLE_API_KEY environment variable.',
        {provider: 'google'},
      ),
    );
  });

  it('takes no API key for Vertex AI', () => {
    stubGoogleEnv();

    const {client} = new GoogleProvider({
      enterprise: true,
      project: 'test-project',
      location: 'us-central1',
    });

    expect(client.vertexai).toBe(true);
  });

  it('wraps the errors of the SDK client', () => {
    const error: unknown = (() => {
      try {
        return new GoogleProvider({enterprise: true, vertexai: false});
      } catch (error) {
        return error;
      }
    })();

    expect(error).toBeInstanceOf(GenAIError);
    expect(error).toMatchObject({
      message: expect.stringMatching(
        /^Could not create the Google client: /,
      ) as string,
      provider: 'google',
      cause: expect.any(Error) as Error,
    });
  });

  it('sends requests to the base URL', async () => {
    vi.stubEnv('GOOGLE_BASE_URL', 'https://ignored.example.com');
    const fakeFetch = fakeGoogleFetch();
    const httpOptions = {
      baseUrl: 'https://ignored.example.com',
      apiVersion: 'v1beta',
      headers: {'x-gateway-key': 'gateway-key'},
      fetch: fakeFetch,
    };
    const provider = new GoogleProvider({
      apiKey: 'test-key',
      baseURL: 'https://gateway.example.com',
      httpOptions,
    });

    const completion = await provider.chatCompletionsCreate('gemini-test', [
      {role: 'user', content: 'Hi'},
    ]);

    expect(completion.choices[0]?.message.content).toBe('Hi!');
    const [url, init] = fakeFetch.mock.calls[0] ?? [];
    expect(url).toBe(
      'https://gateway.example.com/v1beta/models/' +
        'gemini-test:generateContent',
    );
    expect(new Headers(init?.headers).get('x-gateway-key')).toBe('gateway-key');
    // The caller's options keep their own base URL.
    expect(httpOptions.baseUrl).toBe('https://ignored.example.com');
  });

  it('reads the base URL from GOOGLE_BASE_URL', async () => {
    vi.stubEnv('GOOGLE_BASE_URL', 'https://gateway.example.com');
    const fakeFetch = fakeGoogleFetch();
    const provider = new GoogleProvider({
      apiKey: 'test-key',
      httpOptions: {apiVersion: 'v1beta', fetch: fakeFetch},
    });

    await provider.chatCompletionsCreate('gemini-test', [
      {role: 'user', content: 'Hi'},
    ]);

    expect(fakeFetch.mock.calls[0]?.[0]).toBe(
      'https://gateway.example.com/v1beta/models/' +
        'gemini-test:generateContent',
    );
  });

  it('takes the base URL of the HTTP options over GOOGLE_BASE_URL', async () => {
    vi.stubEnv('GOOGLE_BASE_URL', 'https://ignored.example.com');
    const fakeFetch = fakeGoogleFetch();
    const provider = new GoogleProvider({
      apiKey: 'test-key',
      httpOptions: {
        baseUrl: 'https://gateway.example.com',
        apiVersion: 'v1beta',
        fetch: fakeFetch,
      },
    });

    await provider.chatCompletionsCreate('gemini-test', [
      {role: 'user', content: 'Hi'},
    ]);

    expect(fakeFetch.mock.calls[0]?.[0]).toBe(
      'https://gateway.example.com/v1beta/models/' +
        'gemini-test:generateContent',
    );
  });

  it('ignores an empty GOOGLE_BASE_URL', async () => {
    vi.stubEnv('GOOGLE_BASE_URL', '');
    vi.stubEnv('GOOGLE_GEMINI_BASE_URL', undefined);
    const fakeFetch = fakeGoogleFetch();
    const provider = new GoogleProvider({
      apiKey: 'test-key',
      httpOptions: {apiVersion: 'v1beta', fetch: fakeFetch},
    });

    await provider.chatCompletionsCreate('gemini-test', [
      {role: 'user', content: 'Hi'},
    ]);

    expect(fakeFetch.mock.calls[0]?.[0]).toBe(
      'https://generativelanguage.googleapis.com/v1beta/models/' +
        'gemini-test:generateContent',
    );
  });
});
