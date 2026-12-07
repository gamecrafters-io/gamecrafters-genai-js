import {describe, expect, it} from 'vitest';
import type {Message} from '../../src/framework/chat.js';
import {
  OpenAICompliantMessageConverter,
  contentText,
  isRecord,
  parseArguments,
  parseDataUrl,
  withoutUnsetValues,
} from '../../src/framework/converter.js';

const SIGNATURE = {google: {thought_signature: 'c2lnbmF0dXJlLTE='}};

/** An assistant turn with reasoning and a signed tool call, and its answer. */
const MESSAGES: readonly Message[] = [
  {role: 'system', content: 'Be brief.', name: null},
  {role: 'user', content: 'What is the weather in Paris?'},
  {
    role: 'assistant',
    content: null,
    reasoning_content: 'Use the tool.',
    refusal: null,
    tool_calls: [
      {
        id: 'call_1',
        type: 'function',
        function: {name: 'get_weather', arguments: '{"city": "Paris"}'},
        extra_content: SIGNATURE,
      },
    ],
  },
  {role: 'tool', tool_call_id: 'call_1', content: '"Sunny"'},
];

describe('OpenAICompliantMessageConverter', () => {
  it('drops the fields that the OpenAI format lacks', () => {
    const converted = new OpenAICompliantMessageConverter().convertRequest(
      MESSAGES,
    );

    expect(converted).toStrictEqual([
      {role: 'system', content: 'Be brief.'},
      {role: 'user', content: 'What is the weather in Paris?'},
      {
        role: 'assistant',
        tool_calls: [
          {
            id: 'call_1',
            type: 'function',
            function: {name: 'get_weather', arguments: '{"city": "Paris"}'},
          },
        ],
      },
      {role: 'tool', tool_call_id: 'call_1', content: '"Sunny"'},
    ]);
  });

  it('keeps the reasoning content when asked', () => {
    const converted = new OpenAICompliantMessageConverter({
      sendReasoningContent: true,
    }).convertRequest(MESSAGES);

    expect(converted[2]).toMatchObject({reasoning_content: 'Use the tool.'});
    expect(converted[2]?.tool_calls?.[0]).not.toHaveProperty('extra_content');
  });

  it('does not modify the messages', () => {
    const before = structuredClone(MESSAGES);

    new OpenAICompliantMessageConverter().convertRequest(MESSAGES);

    expect(MESSAGES).toStrictEqual(before);
    expect(MESSAGES[2]?.tool_calls?.[0]?.extra_content).toBe(SIGNATURE);
  });

  it('copies an OpenAI-shaped response as plain data', () => {
    const response = {
      id: 'chatcmpl-1',
      object: 'chat.completion',
      created: 1700000000,
      model: 'deepseek-test',
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: 'Hi!',
            reasoning_content: 'Say hi.',
          },
          finish_reason: 'stop',
        },
      ],
    };
    // The SDK adds the request ID as a property that JSON leaves out.
    Object.defineProperty(response, '_request_id', {value: 'req_1'});

    const completion = new OpenAICompliantMessageConverter().convertResponse(
      response,
    );

    expect(completion).toStrictEqual({...response});
    expect(completion).not.toBe(response);
    expect(completion.choices[0]?.message.reasoning_content).toBe('Say hi.');
    expect(completion).not.toHaveProperty('_request_id');
  });

  it('copies an OpenAI-shaped chunk as plain data', () => {
    const chunk = {
      id: 'chatcmpl-1',
      object: 'chat.completion.chunk',
      created: 1700000000,
      model: 'gpt-test',
      choices: [{index: 0, delta: {content: 'Hi'}, finish_reason: null}],
    };

    const converted = new OpenAICompliantMessageConverter().convertChunk(chunk);

    expect(converted).toStrictEqual(chunk);
    expect(converted).not.toBe(chunk);
  });
});

describe('contentText', () => {
  it.each([
    [null, ''],
    ['', ''],
    ['Hello', 'Hello'],
    [
      [
        {type: 'text', text: 'Look'},
        {type: 'image_url', image_url: {url: 'https://example.com/a.png'}},
        {type: 'text', text: ''},
        {type: 'text', text: 'here.'},
      ],
      'Look\nhere.',
    ],
  ] as const)('returns the text of %j', (content, text) => {
    expect(contentText(content)).toBe(text);
  });
});

describe('parseDataUrl', () => {
  it('splits a base64 data URL', () => {
    expect(parseDataUrl('DATA:Image/PNG;base64,iVBORw0K\nGgo=')).toEqual({
      mediaType: 'image/png',
      data: 'iVBORw0K\nGgo=',
    });
  });

  it.each([
    'https://example.com/a.png',
    'data:image/png,not-base64',
    'data:;base64,iVBORw0K',
  ])('returns undefined for %s', (url) => {
    expect(parseDataUrl(url)).toBeUndefined();
  });
});

describe('parseArguments', () => {
  it.each([
    [undefined, {}],
    [null, {}],
    ['', {}],
    ['{"city": "Paris", "days": 2}', {city: 'Paris', days: 2}],
    [{city: 'Paris'}, {city: 'Paris'}],
  ] as const)('parses %j', (args, parsed) => {
    expect(parseArguments(args)).toEqual(parsed);
  });

  it('returns a copy of arguments given as an object', () => {
    const args = {city: 'Paris'};

    expect(parseArguments(args)).not.toBe(args);
  });

  it.each(['[1, 2]', '"Paris"', 'null', '{"city": '])(
    'rejects %j, which is not a JSON object',
    (args) => {
      expect(() => parseArguments(args)).toThrow(
        new TypeError(
          `Tool call arguments must be a JSON object, got ${JSON.stringify(args)}.`,
        ),
      );
    },
  );
});

describe('withoutUnsetValues', () => {
  it('drops the properties that are null or undefined', () => {
    expect(
      withoutUnsetValues({
        a: null,
        b: undefined,
        c: 0,
        d: '',
        e: false,
        f: [],
      }),
    ).toStrictEqual({c: 0, d: '', e: false, f: []});
  });
});

describe('isRecord', () => {
  it.each([
    [{}, true],
    [{a: 1}, true],
    [[], false],
    [null, false],
    ['{}', false],
  ])('tells whether %j is a record', (value, expected) => {
    expect(isRecord(value)).toBe(expected);
  });
});
