import {OpenAIError} from 'openai';
import {afterEach, describe, expect, it, vi} from 'vitest';
import {GenAIError} from '../../src/errors.js';
import {DeepSeekProvider} from '../../src/providers/deepseek.js';

const COMPLETION = {
  id: 'chatcmpl-1',
  object: 'chat.completion',
  created: 1700000000,
  model: 'deepseek-test',
  choices: [
    {
      index: 0,
      message: {
        role: 'assistant',
        content: 'Sunny.',
        reasoning_content: 'The tool said so.',
      },
      finish_reason: 'stop',
    },
  ],
} as const;

const RATING_SCHEMA = {
  type: 'object',
  properties: {score: {type: 'integer'}},
  required: ['score'],
  additionalProperties: false,
};

afterEach(() => {
  vi.unstubAllEnvs();
});

describe('DeepSeekProvider', () => {
  it('uses the DeepSeek API and key', () => {
    vi.stubEnv('DEEPSEEK_BASE_URL', undefined);
    vi.stubEnv('DEEPSEEK_API_KEY', 'deepseek-key');
    vi.stubEnv('OPENAI_BASE_URL', 'https://openai.example.com/v1');

    const {client} = new DeepSeekProvider();

    expect(client.baseURL).toBe('https://api.deepseek.com');
    expect(client.apiKey).toBe('deepseek-key');
  });

  it('reads the base URL from DEEPSEEK_BASE_URL', () => {
    vi.stubEnv('DEEPSEEK_BASE_URL', 'https://gateway.example.com');

    const {client} = new DeepSeekProvider({apiKey: 'test-key'});

    expect(client.baseURL).toBe('https://gateway.example.com');
  });

  it('takes the configuration over the environment', () => {
    vi.stubEnv('DEEPSEEK_BASE_URL', 'https://ignored.example.com');
    vi.stubEnv('DEEPSEEK_API_KEY', 'deepseek-key');

    const {client} = new DeepSeekProvider({
      apiKey: 'config-key',
      baseURL: 'https://deepseek.example.com',
    });

    expect(client.baseURL).toBe('https://deepseek.example.com');
    expect(client.apiKey).toBe('config-key');
  });

  it('never falls back to the OpenAI key', () => {
    vi.stubEnv('DEEPSEEK_API_KEY', undefined);
    vi.stubEnv('OPENAI_API_KEY', 'openai-key');

    expect(() => new DeepSeekProvider()).toThrow(
      new GenAIError(
        'No DeepSeek API key: set apiKey in the provider config or the ' +
          'DEEPSEEK_API_KEY environment variable.',
        {provider: 'deepseek'},
      ),
    );
  });

  it('sends the reasoning content back', async () => {
    const provider = new DeepSeekProvider({apiKey: 'test-key'});
    const create = vi
      .spyOn(provider.client.chat.completions, 'create')
      .mockImplementation(() => Promise.resolve(COMPLETION) as never);

    const completion = await provider.chatCompletionsCreate('deepseek-test', [
      {role: 'user', content: 'Weather?'},
      {
        role: 'assistant',
        content: null,
        reasoning_content: 'Use the tool.',
        tool_calls: [
          {
            id: 'call_1',
            type: 'function',
            function: {name: 'get_weather', arguments: '{}'},
          },
        ],
      },
      {role: 'tool', tool_call_id: 'call_1', content: '"Sunny"'},
    ]);

    expect(create.mock.calls[0]?.[0].messages[1]).toStrictEqual({
      role: 'assistant',
      reasoning_content: 'Use the tool.',
      tool_calls: [
        {
          id: 'call_1',
          type: 'function',
          function: {name: 'get_weather', arguments: '{}'},
        },
      ],
    });
    expect(completion.choices[0]?.message.reasoning_content).toBe(
      'The tool said so.',
    );
  });

  it('asks for a JSON object that matches the schema', async () => {
    const provider = new DeepSeekProvider({apiKey: 'test-key'});
    const create = vi
      .spyOn(provider.client.chat.completions, 'create')
      .mockImplementation(() => Promise.resolve(COMPLETION) as never);
    const messages = [{role: 'user', content: 'Rate the answer.'}] as const;

    await provider.chatCompletionsCreate('deepseek-test', messages, {
      response_format: {
        type: 'json_schema',
        json_schema: {name: 'rating', schema: RATING_SCHEMA, strict: true},
      },
    });

    const request = create.mock.calls[0]?.[0];
    expect(request?.response_format).toStrictEqual({type: 'json_object'});
    expect(request?.messages).toStrictEqual([
      {role: 'user', content: 'Rate the answer.'},
      {
        role: 'system',
        content:
          'Reply with a JSON object that matches this JSON schema, rather ' +
          `than the schema itself: ${JSON.stringify(RATING_SCHEMA)}`,
      },
    ]);
    expect(messages).toHaveLength(1);
  });

  it('asks for a JSON object without a schema', async () => {
    const provider = new DeepSeekProvider({apiKey: 'test-key'});
    const create = vi
      .spyOn(provider.client.chat.completions, 'create')
      .mockImplementation(() => Promise.resolve(COMPLETION) as never);

    await provider.chatCompletionsCreate('deepseek-test', [], {
      response_format: {type: 'json_schema', json_schema: {name: 'a'}},
    });

    const request = create.mock.calls[0]?.[0];
    expect(request?.response_format).toStrictEqual({type: 'json_object'});
    expect(request?.messages).toStrictEqual([
      {role: 'system', content: 'Reply with a JSON object.'},
    ]);
  });

  it.each([{type: 'json_object'}, {type: 'text'}] as const)(
    'sends the response format %o as it is',
    async (responseFormat) => {
      const provider = new DeepSeekProvider({apiKey: 'test-key'});
      const create = vi
        .spyOn(provider.client.chat.completions, 'create')
        .mockImplementation(() => Promise.resolve(COMPLETION) as never);

      await provider.chatCompletionsCreate(
        'deepseek-test',
        [{role: 'user', content: 'Reply in JSON.'}],
        {response_format: responseFormat},
      );

      const request = create.mock.calls[0]?.[0];
      expect(request?.response_format).toBe(responseFormat);
      expect(request?.messages).toStrictEqual([
        {role: 'user', content: 'Reply in JSON.'},
      ]);
    },
  );

  it('names DeepSeek in its errors', async () => {
    const provider = new DeepSeekProvider({apiKey: 'test-key'});
    const failure = new OpenAIError('Insufficient balance.');
    vi.spyOn(provider.client.chat.completions, 'create').mockImplementation(
      () => Promise.reject(failure) as never,
    );

    await expect(
      provider.chatCompletionsCreate('deepseek-test', []),
    ).rejects.toMatchObject({
      message: 'The DeepSeek request failed: Insufficient balance.',
      provider: 'deepseek',
      cause: failure,
    });
  });
});
