import {describe, expect, expectTypeOf, it} from 'vitest';
import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionMessage,
  ChatCompletionMessageToolCall,
  ChatCompletionRequest,
  ChatCompletionTool,
  Choice,
  ChoiceDelta,
  ContentPart,
  ImageUrlContentPart,
  Message,
  ProviderRequestParams,
  RequestOptions,
  TextContentPart,
} from '../../src/framework/index.js';

// `npm run typecheck` checks the `expectTypeOf` assertions, which always pass
// at run time.

const CREATED = 1765000000;

const QUESTION: Message = {
  role: 'user',
  content: [
    {type: 'text', text: 'What is the weather where this photo was taken?'},
    {
      type: 'image_url',
      image_url: {url: 'data:image/png;base64,iVBORw0KGgo=', detail: 'low'},
    },
  ],
};

const WEATHER_TOOL: ChatCompletionTool = {
  type: 'function',
  function: {
    name: 'get_weather',
    description: 'Get the weather for a city.',
    parameters: {
      type: 'object',
      properties: {city: {type: 'string'}},
      required: ['city'],
    },
  },
};

const TOOL_CALL_RESPONSE: ChatCompletion = {
  id: 'chatcmpl-123',
  object: 'chat.completion',
  created: CREATED,
  model: 'gpt-5-mini',
  choices: [
    {
      index: 0,
      message: {
        role: 'assistant',
        content: null,
        refusal: null,
        tool_calls: [
          {
            id: 'call_1',
            type: 'function',
            function: {name: 'get_weather', arguments: '{"city": "Paris"}'},
          },
        ],
      },
      finish_reason: 'tool_calls',
      logprobs: null,
    },
  ],
  usage: {
    prompt_tokens: 120,
    completion_tokens: 30,
    total_tokens: 150,
    prompt_tokens_details: {cached_tokens: 100, audio_tokens: 0},
    completion_tokens_details: {reasoning_tokens: 12},
  },
  service_tier: 'default',
  system_fingerprint: 'fp_123',
};

const TOOL_MESSAGE: Message = {
  role: 'tool',
  tool_call_id: 'call_1',
  name: 'get_weather',
  content: '"Sunny"',
};

function completion(
  message: ChatCompletionMessage,
  finishReason: string,
): ChatCompletion {
  return {
    id: 'chatcmpl-456',
    object: 'chat.completion',
    created: CREATED,
    model: 'gpt-5-mini',
    choices: [{index: 0, message, finish_reason: finishReason}],
  };
}

describe('Message', () => {
  it('takes text, or text and image parts, as content', () => {
    expectTypeOf<NonNullable<Message['content']>>().toEqualTypeOf<
      string | ContentPart[]
    >();
    expectTypeOf<ContentPart>().toEqualTypeOf<
      TextContentPart | ImageUrlContentPart
    >();
    expectTypeOf<ContentPart['type']>().toEqualTypeOf<'text' | 'image_url'>();
  });

  it('allows only the wire format roles', () => {
    expectTypeOf<Message['role']>().toEqualTypeOf<
      'developer' | 'system' | 'user' | 'assistant' | 'tool'
    >();
    expectTypeOf<{role: 'robot'; content: string}>().not.toExtend<Message>();
  });

  it('carries only function tool calls', () => {
    expectTypeOf<{
      id: string;
      type: 'custom';
      function: {name: string; arguments: string};
    }>().not.toExtend<ChatCompletionMessageToolCall>();
  });
});

describe('ChatCompletion', () => {
  it('gives the text of a choice without content parts', () => {
    expectTypeOf<Choice['message']['content']>().toEqualTypeOf<string | null>();
    expectTypeOf<ChatCompletionMessage>().toExtend<Message>();
  });

  it('requires the wire format fields', () => {
    expectTypeOf<{choices: Choice[]}>().not.toExtend<ChatCompletion>();
    expectTypeOf<{
      id: string;
      object: 'chat.completion.chunk';
      created: number;
      model: string;
      choices: Choice[];
    }>().not.toExtend<ChatCompletion>();
  });

  it('round-trips through JSON', () => {
    const restored: unknown = JSON.parse(JSON.stringify(TOOL_CALL_RESPONSE));

    expect(restored).toStrictEqual(TOOL_CALL_RESPONSE);
  });

  it('carries the tool loop history', () => {
    const answer = completion(
      {role: 'assistant', content: 'It is sunny in Paris.'},
      'stop',
    );
    const [toolCallChoice] = TOOL_CALL_RESPONSE.choices;
    const [answerChoice] = answer.choices;
    if (toolCallChoice === undefined || answerChoice === undefined) {
      throw new Error('Each completion needs a choice.');
    }

    answer.intermediate_responses = [TOOL_CALL_RESPONSE];
    answerChoice.intermediate_messages = [
      toolCallChoice.message,
      TOOL_MESSAGE,
      answerChoice.message,
    ];

    expectTypeOf<ChatCompletion['intermediate_responses']>().toEqualTypeOf<
      ChatCompletion[] | undefined
    >();
    expectTypeOf<Choice['intermediate_messages']>().toEqualTypeOf<
      Message[] | undefined
    >();
    const restored = JSON.parse(JSON.stringify(answer)) as ChatCompletion;
    expect(restored).toStrictEqual(answer);
    expect(restored.choices[0]?.intermediate_messages?.[1]).toStrictEqual(
      TOOL_MESSAGE,
    );
    expect(restored.intermediate_responses?.[0]).toStrictEqual(
      TOOL_CALL_RESPONSE,
    );
  });
});

describe('ChatCompletionChunk', () => {
  const toolCallChunk: ChatCompletionChunk = {
    id: 'chatcmpl-123',
    object: 'chat.completion.chunk',
    created: CREATED,
    model: 'gpt-5-mini',
    choices: [
      {
        index: 0,
        delta: {
          role: 'assistant',
          tool_calls: [
            {
              index: 0,
              id: 'call_1',
              type: 'function',
              function: {name: 'get_weather', arguments: ''},
            },
          ],
        },
        finish_reason: null,
      },
    ],
  };

  it('carries fragments in deltas whose fields are all optional', () => {
    expectTypeOf<Record<string, never>>().toExtend<ChoiceDelta>();
    expectTypeOf<ChoiceDelta['content']>().toEqualTypeOf<
      string | null | undefined
    >();
  });

  it('reports usage in a chunk without choices', () => {
    const usageChunk: ChatCompletionChunk = {
      id: 'chatcmpl-123',
      object: 'chat.completion.chunk',
      created: CREATED,
      model: 'gpt-5-mini',
      choices: [],
      usage: {prompt_tokens: 5, completion_tokens: 7, total_tokens: 12},
    };

    expect(JSON.parse(JSON.stringify(usageChunk))).toStrictEqual(usageChunk);
  });

  it('round-trips through JSON', () => {
    const restored: unknown = JSON.parse(JSON.stringify(toolCallChunk));

    expect(restored).toStrictEqual(toolCallChunk);
  });
});

describe('ChatCompletionRequest', () => {
  it('names the provider and model and passes other parameters through', () => {
    const request: ChatCompletionRequest = {
      model: 'openai/gpt-5-mini',
      messages: [QUESTION, TOOL_MESSAGE],
      temperature: 0,
      max_tokens: 256,
      top_p: 1,
      stop: ['END'],
      tools: [WEATHER_TOOL],
      tool_choice: {type: 'function', function: {name: 'get_weather'}},
      stream: false,
      max_turns: 3,
      reasoning_effort: 'low',
    };

    expectTypeOf(request).toExtend<ProviderRequestParams>();
    expect(request.reasoning_effort).toBe('low');
  });

  it('takes the messages and tools as read-only lists', () => {
    expectTypeOf<readonly Message[]>().toExtend<
      ChatCompletionRequest['messages']
    >();
    expectTypeOf<readonly ChatCompletionTool[]>().toExtend<
      NonNullable<ProviderRequestParams['tools']>
    >();
  });

  it('takes an abort signal, a timeout, and headers as options', () => {
    expectTypeOf<RequestOptions>().toEqualTypeOf<{
      signal?: AbortSignal;
      timeout?: number;
      headers?: Record<string, string>;
    }>();
  });
});
