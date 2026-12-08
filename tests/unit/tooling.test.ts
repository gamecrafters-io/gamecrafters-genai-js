import {describe, expect, expectTypeOf, it, vi} from 'vitest';
import * as z from 'zod';
import type {
  ChatCompletionMessageToolCall,
  ChatCompletionTool,
} from '../../src/framework/chat.js';
import {Tool, Tools, tool} from '../../src/utilities/tooling.js';

const getWeather = tool(({city, days}) => ({city, days, forecast: 'sunny'}), {
  name: 'get_weather',
  description: 'Returns the weather forecast for a city.',
  parameters: z.object({
    city: z.string().describe('The city.'),
    days: z.number().int().min(1).default(1),
  }),
});

const GET_WEATHER_DEFINITION: ChatCompletionTool = {
  type: 'function',
  function: {
    name: 'get_weather',
    description: 'Returns the weather forecast for a city.',
    parameters: {
      type: 'object',
      properties: {
        city: {type: 'string', description: 'The city.'},
        days: {
          default: 1,
          type: 'integer',
          minimum: 1,
          maximum: Number.MAX_SAFE_INTEGER,
        },
      },
      required: ['city'],
    },
  },
};

/** A category that contains categories, which JSON Schema cannot inline. */
const category = z.object({
  name: z.string(),
  get children() {
    return z.array(category);
  },
});

function toolCall(
  id: string,
  name: string,
  args: string,
): ChatCompletionMessageToolCall {
  return {id, type: 'function', function: {name, arguments: args}};
}

describe('tool', () => {
  it('describes a function by its name, description and parameters', () => {
    expect(getWeather).toBeInstanceOf(Tool);
    expect(getWeather).toMatchObject(GET_WEATHER_DEFINITION);
    expect(getWeather.toJSON()).toStrictEqual(GET_WEATHER_DEFINITION);
    expect(JSON.parse(JSON.stringify(getWeather)) as unknown).toEqual(
      GET_WEATHER_DEFINITION,
    );
  });

  it('inlines definitions and flattens nullable types', () => {
    const place = z.object({city: z.string()}).meta({id: 'Place'});
    const placeSchema = {
      type: 'object',
      properties: {city: {type: 'string'}},
      required: ['city'],
    };

    const planTrip = tool(() => 'Booked.', {
      name: 'plan_trip',
      parameters: z.object({
        from: place,
        to: place.describe('The destination.'),
        stops: z.array(place).nullish(),
        note: z.string().nullable(),
        budget: z.number().min(0).nullable().optional(),
        mode: z.enum(['train', 'bus']).nullable(),
      }),
    });

    expect(planTrip.function.parameters).toStrictEqual({
      type: 'object',
      properties: {
        from: placeSchema,
        to: {...placeSchema, description: 'The destination.'},
        stops: {type: 'array', items: placeSchema},
        note: {type: 'string'},
        budget: {type: 'number', minimum: 0},
        mode: {type: 'string', enum: ['train', 'bus']},
      },
      required: ['from', 'to', 'note', 'mode'],
    });
  });

  it('inlines parameters that have an ID of their own', () => {
    const parameters = z.object({city: z.string()}).meta({id: 'CityQuery'});

    const getTime = tool(() => '12:00', {name: 'get_time', parameters});

    expect(getTime.function.parameters).toStrictEqual({
      type: 'object',
      properties: {city: {type: 'string'}},
      required: ['city'],
    });
  });

  it('turns unions into anyOf', () => {
    const draw = tool(() => 'Drawn.', {
      name: 'draw',
      parameters: z.object({
        shape: z.discriminatedUnion('kind', [
          z.object({kind: z.literal('circle'), radius: z.number()}),
          z.object({kind: z.literal('square'), side: z.number()}),
        ]),
        label: z.union([z.string(), z.number(), z.null()]),
      }),
    });

    expect(draw.function.parameters).toStrictEqual({
      type: 'object',
      properties: {
        shape: {
          anyOf: [
            {
              type: 'object',
              properties: {
                kind: {type: 'string', const: 'circle'},
                radius: {type: 'number'},
              },
              required: ['kind', 'radius'],
            },
            {
              type: 'object',
              properties: {
                kind: {type: 'string', const: 'square'},
                side: {type: 'number'},
              },
              required: ['kind', 'side'],
            },
          ],
        },
        label: {anyOf: [{type: 'string'}, {type: 'number'}]},
      },
      required: ['shape', 'label'],
    });
  });

  it('describes a function without parameters or a description', () => {
    function ping(): string {
      return 'pong';
    }

    expect(tool(ping, {parameters: z.object({})}).toJSON()).toStrictEqual({
      type: 'function',
      function: {name: 'ping', parameters: {type: 'object', properties: {}}},
    });
  });

  it('takes the name from the options, or else from the function', () => {
    const lookUp = () => 'Found.';

    expect(tool(lookUp, {parameters: z.object({})}).function.name).toBe(
      'lookUp',
    );
    expect(
      tool(lookUp, {name: 'look_up', parameters: z.object({})}).function.name,
    ).toBe('look_up');
  });

  it('rejects an anonymous function without a name', () => {
    expect(() => tool(() => 'Done.', {parameters: z.object({})})).toThrow(
      new TypeError(
        'A tool needs a name: pass options.name for an anonymous function.',
      ),
    );
  });

  it.each([
    {
      name: 'schedule',
      parameters: z.object({when: z.date()}),
      reason: 'Date cannot be represented in JSON Schema',
    },
    {
      name: 'save_tree',
      parameters: category,
      reason: 'Recursive types are not supported.',
    },
    {
      name: 'save_forest',
      parameters: z.object({root: category}),
      reason: 'Recursive types are not supported.',
    },
  ])(
    'rejects parameters that JSON Schema cannot describe: $name',
    ({name, parameters, reason}) => {
      expect(() => tool(() => null, {name, parameters})).toThrow(
        new TypeError(
          `Cannot describe the parameters of tool "${name}": ${reason}`,
        ),
      );
    },
  );

  it('types the arguments by the schema', () => {
    expectTypeOf(getWeather.func)
      .parameter(0)
      .toEqualTypeOf<{city: string; days: number}>();
    expectTypeOf(getWeather).toExtend<ChatCompletionTool>();
  });
});

describe('Tools', () => {
  it('gives copies of the definitions, in the order given', () => {
    const getTime: ChatCompletionTool = {
      type: 'function',
      function: {name: 'get_time', parameters: {type: 'object'}},
    };
    const googleSearch = {googleSearch: {}} as unknown as ChatCompletionTool;
    const tools = new Tools([getTime, getWeather, googleSearch]);

    const definitions = tools.definitions();
    definitions[0].function.name = 'get_date';
    definitions[1].function.description = 'Changed.';

    expect(tools.definitions()).toStrictEqual([
      getTime,
      GET_WEATHER_DEFINITION,
      googleSearch,
    ]);
    expect(getWeather.function.description).toBe(
      'Returns the weather forecast for a city.',
    );
  });

  it('copies the definitions it gets', () => {
    const getTime = {
      type: 'function',
      function: {name: 'get_time'},
    } satisfies ChatCompletionTool;
    const tools = new Tools([getTime]);

    getTime.function.name = 'get_date';

    expect(tools.definitions()).toStrictEqual([
      {type: 'function', function: {name: 'get_time'}},
    ]);
  });

  it.each([
    {label: 'a function', value: getWeather.func, kind: 'function'},
    {label: 'null', value: null, kind: 'null'},
    {label: 'a string', value: 'get_weather', kind: 'string'},
  ])('rejects $label, which is not a tool', ({value, kind}) => {
    expect(() => new Tools([value as unknown as ChatCompletionTool])).toThrow(
      new TypeError(
        'A tool must be a Tool, made with tool(), or a tool definition ' +
          `object, got ${kind}.`,
      ),
    );
  });

  it('rejects two tools with the same name', () => {
    const definition: ChatCompletionTool = {
      type: 'function',
      function: {name: 'get_weather'},
    };

    expect(() => new Tools([getWeather, definition])).toThrow(
      new TypeError('More than one tool is named "get_weather".'),
    );
  });

  it('runs parallel calls with validated arguments', async () => {
    const echo = tool((args) => args, {
      name: 'echo',
      parameters: z.object({
        text: z.string(),
        times: z.number().int().default(1),
      }),
    });
    const tools = new Tools([getWeather, echo]);

    const messages = await tools.executeTools([
      toolCall('call_1', 'get_weather', '{"city": "Paris"}'),
      toolCall('call_2', 'echo', '{"text": "Hi", "loud": true}'),
      toolCall('call_3', 'get_weather', '{"city": "Rome", "days": 3}'),
    ]);

    expect(messages).toStrictEqual([
      {
        role: 'tool',
        tool_call_id: 'call_1',
        name: 'get_weather',
        content: '{"city":"Paris","days":1,"forecast":"sunny"}',
      },
      {
        role: 'tool',
        tool_call_id: 'call_2',
        name: 'echo',
        content: '{"text":"Hi","times":1}',
      },
      {
        role: 'tool',
        tool_call_id: 'call_3',
        name: 'get_weather',
        content: '{"city":"Rome","days":3,"forecast":"sunny"}',
      },
    ]);
  });

  it('runs async and sync functions concurrently', async () => {
    const {promise: started, resolve: start} = Promise.withResolvers<void>();
    // The first call can finish only once the second has started.
    const wait = tool(
      async () => {
        await started;
        return 'Waited.';
      },
      {name: 'wait', parameters: z.object({})},
    );
    const go = tool(
      () => {
        start();
        return 'Went.';
      },
      {name: 'go', parameters: z.object({})},
    );

    const messages = await new Tools([wait, go]).executeTools([
      toolCall('call_1', 'wait', '{}'),
      toolCall('call_2', 'go', '{}'),
    ]);

    expect(messages.map((message) => message.content)).toEqual([
      '"Waited."',
      '"Went."',
    ]);
  });

  it('validates every call before running any', async () => {
    const record = vi.fn(() => 'Recorded.');
    const tools = new Tools([
      getWeather,
      tool(record, {name: 'record', parameters: z.object({text: z.string()})}),
    ]);

    const error: unknown = await tools
      .executeTools([
        toolCall('call_1', 'record', '{"text": "Hi"}'),
        toolCall('call_2', 'get_weather', '{"days": 2}'),
      ])
      .catch((e: unknown) => e);

    expect(error).toBeInstanceOf(TypeError);
    expect(error).toMatchObject({
      message:
        'Invalid arguments for tool "get_weather":\n' +
        '✖ Invalid input: expected string, received undefined\n' +
        '  → at city',
      cause: expect.any(z.ZodError) as unknown,
    });
    expect(record).not.toHaveBeenCalled();
  });

  it('rejects arguments that are not a JSON object', async () => {
    const tools = new Tools([getWeather]);

    await expect(
      tools.executeTools([toolCall('call_1', 'get_weather', '[1, 2]')]),
    ).rejects.toThrow(
      new TypeError(
        'Invalid arguments for tool "get_weather": Tool call arguments must ' +
          'be a JSON object, got "[1, 2]".',
      ),
    );
  });

  it.each(['get_time', 'nope'])(
    'rejects a call of %s, which has no function',
    async (name) => {
      const tools = new Tools([
        getWeather,
        {type: 'function', function: {name: 'get_time'}},
      ]);

      await expect(
        tools.executeTools([toolCall('call_1', name, '{}')]),
      ).rejects.toThrow(
        new TypeError(
          `Cannot run tool "${name}": no function of these tools has that name.`,
        ),
      );
    },
  );

  it.each([{toolCalls: undefined}, {toolCalls: null}, {toolCalls: []}])(
    'returns no messages for the tool calls $toolCalls',
    async ({toolCalls}) => {
      expect(await new Tools([getWeather]).executeTools(toolCalls)).toEqual([]);
    },
  );

  it.each([
    {result: 'Sunny', content: '"Sunny"'},
    {result: undefined, content: 'null'},
    {result: null, content: 'null'},
    {result: [1, 2.5, true], content: '[1,2.5,true]'},
    {result: {city: 'Oslo', country: undefined}, content: '{"city":"Oslo"}'},
    {
      result: new Date(Date.UTC(2026, 11, 6)),
      content: '"2026-12-06T00:00:00.000Z"',
    },
  ])('sends the result as the JSON $content', async ({result, content}) => {
    const report = tool(() => result, {
      name: 'report',
      parameters: z.object({}),
    });

    const messages = await new Tools([report]).executeTools([
      toolCall('call_1', 'report', '{}'),
    ]);

    expect(messages).toStrictEqual([
      {role: 'tool', tool_call_id: 'call_1', name: 'report', content},
    ]);
  });

  it('rejects a result that JSON cannot represent', async () => {
    const count = tool(() => 10n, {name: 'count', parameters: z.object({})});

    await expect(
      new Tools([count]).executeTools([toolCall('call_1', 'count', '{}')]),
    ).rejects.toThrow(
      new TypeError(
        'Cannot serialize the result of tool "count" as JSON: Do not know ' +
          'how to serialize a BigInt',
      ),
    );
  });

  it('passes on the error of a tool function', async () => {
    const failure = new Error('The weather service is down.');
    const broken = tool(
      () => {
        throw failure;
      },
      {name: 'broken', parameters: z.object({})},
    );

    await expect(
      new Tools([broken]).executeTools([toolCall('call_1', 'broken', '{}')]),
    ).rejects.toBe(failure);
  });
});
