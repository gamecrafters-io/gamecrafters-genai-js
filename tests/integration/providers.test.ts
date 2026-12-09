import {beforeEach, describe, expect, it} from 'vitest';
import * as z from 'zod';
import {Client, responseFormat, tool} from '../../src/index.js';
import type {ChatCompletionTool, Message} from '../../src/index.js';

// A provider's live tests run only when one of its API key variables is set.
// GENAI_TEST_<PROVIDER>_MODEL, such as GENAI_TEST_OPENAI_MODEL, overrides the
// model they use.
const PROVIDERS = [
  {
    providerKey: 'anthropic',
    variables: ['ANTHROPIC_API_KEY'],
    defaultModel: 'claude-haiku-5-5',
  },
  {
    providerKey: 'deepseek',
    variables: ['DEEPSEEK_API_KEY'],
    defaultModel: 'deepseek-flash',
  },
  {
    providerKey: 'google',
    variables: ['GEMINI_API_KEY', 'GOOGLE_API_KEY'],
    defaultModel: 'gemini-flash-latest',
  },
  {
    providerKey: 'openai',
    variables: ['OPENAI_API_KEY'],
    defaultModel: 'gpt-5-mini',
  },
];
/** How long a live test may take, in milliseconds. */
const TIMEOUT = 60_000;
const PING: readonly Message[] = [
  {role: 'user', content: 'Reply with the single word: pong'},
];
const WEATHER_TOOL: ChatCompletionTool = {
  type: 'function',
  function: {
    name: 'get_weather',
    description: 'Returns the current weather in a city.',
    parameters: {
      type: 'object',
      properties: {city: {type: 'string'}},
      required: ['city'],
    },
  },
};

describe.each(PROVIDERS)(
  '$providerKey',
  {timeout: TIMEOUT},
  ({providerKey, variables, defaultModel}) => {
    const modelVariable = `GENAI_TEST_${providerKey.toUpperCase()}_MODEL`;
    const model = `${providerKey}/${process.env[modelVariable] || defaultModel}`;

    beforeEach(({skip}) => {
      skip(
        !variables.some((variable) => process.env[variable]),
        `${variables.join(' or ')} is not set`,
      );
    });

    it('answers', async () => {
      const response = await new Client().chat.completions.create({
        model,
        messages: PING,
      });

      expect(response.choices[0]?.message.content?.toLowerCase()).toContain(
        'pong',
      );
      expect(response.usage?.total_tokens).toBeGreaterThan(0);
    });

    it('streams an answer', async () => {
      const stream = await new Client().chat.completions.create({
        model,
        messages: PING,
        stream: true,
      });

      let content = '';
      for await (const chunk of stream) {
        content += chunk.choices[0]?.delta.content ?? '';
      }

      expect(content.toLowerCase()).toContain('pong');
    });

    it('sends a tool call and its result back', async () => {
      const client = new Client();
      const messages: Message[] = [
        {role: 'user', content: 'Use the tool: what is the weather in Paris?'},
      ];

      const first = await client.chat.completions.create({
        model,
        messages,
        tools: [WEATHER_TOOL],
        tool_choice: 'required',
      });
      const {message: assistant, finish_reason: finishReason} =
        first.choices[0];
      expect(finishReason).toBe('tool_calls');
      expect(assistant.tool_calls?.length).toBeGreaterThan(0);
      messages.push(assistant);
      for (const toolCall of assistant.tool_calls ?? []) {
        messages.push({
          role: 'tool',
          tool_call_id: toolCall.id,
          name: toolCall.function.name,
          content: '{"forecast": "sunny", "celsius": 21}',
        });
      }
      const final = await client.chat.completions.create({
        model,
        messages,
        tools: [WEATHER_TOOL],
      });

      const answer = final.choices[0]?.message.content?.toLowerCase() ?? '';
      expect(answer).toMatch(/21|sunny/);
    });

    it('answers in the response format', async () => {
      const capital = z.object({country: z.string(), city: z.string()});

      const response = await new Client().chat.completions.create({
        model,
        messages: [{role: 'user', content: 'What is the capital of France?'}],
        response_format: responseFormat({name: 'capital', schema: capital}),
      });

      const answer = capital.parse(
        JSON.parse(response.choices[0]?.message.content ?? ''),
      );
      expect(answer.city.toLowerCase()).toContain('paris');
    });

    it('runs the tool loop', async () => {
      const getWeather = tool(
        ({city}) => ({city, forecast: 'sunny', celsius: 21}),
        {
          name: 'get_weather',
          description: 'Returns the current weather in a city.',
          parameters: z.object({city: z.string()}),
        },
      );

      const response = await new Client().chat.completions.create({
        model,
        messages: [
          {
            role: 'user',
            content: 'Use the tool: what is the weather in Paris?',
          },
        ],
        tools: [getWeather],
        max_turns: 3,
      });

      const answer = response.choices[0]?.message.content?.toLowerCase() ?? '';
      expect(answer).toMatch(/21|sunny/);
      expect(response.intermediate_responses?.length).toBeGreaterThan(0);
    });
  },
);
