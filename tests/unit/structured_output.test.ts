import {describe, expect, it} from 'vitest';
import * as z from 'zod';
import {responseFormat} from '../../src/utilities/structured_output.js';

const STEP_SCHEMA = {
  type: 'object',
  properties: {
    explanation: {type: 'string'},
    output: {type: 'string'},
  },
  required: ['explanation', 'output'],
  additionalProperties: false,
};

const step = z.object({explanation: z.string(), output: z.string()});

/** A category that contains categories, which JSON Schema cannot inline. */
const category = z.object({
  name: z.string(),
  get children() {
    return z.array(category);
  },
});

describe('responseFormat', () => {
  it('makes a strict json_schema format of a schema', () => {
    const format = responseFormat({
      name: 'solution',
      description: 'A solution, step by step.',
      schema: z.object({
        steps: z.array(step),
        final_step: step.describe('The last step.'),
        note: z.string().nullable(),
        hint: z.string().optional(),
        scores: z.record(z.string(), z.number()).default({}),
      }),
    });

    expect(format).toStrictEqual({
      type: 'json_schema',
      json_schema: {
        name: 'solution',
        description: 'A solution, step by step.',
        schema: {
          type: 'object',
          properties: {
            steps: {type: 'array', items: STEP_SCHEMA},
            final_step: {...STEP_SCHEMA, description: 'The last step.'},
            note: {type: ['string', 'null']},
            hint: {type: 'string'},
            scores: {
              default: {},
              type: 'object',
              propertyNames: {type: 'string'},
              additionalProperties: {type: 'number'},
            },
          },
          required: ['steps', 'final_step', 'note', 'hint', 'scores'],
          additionalProperties: false,
        },
        strict: true,
      },
    });
  });

  it('leaves out a description it does not get', () => {
    const format = responseFormat({name: 'step', schema: step});

    expect(format.json_schema).toStrictEqual({
      name: 'step',
      schema: STEP_SCHEMA,
      strict: true,
    });
  });

  it('turns a discriminated union into anyOf', () => {
    const format = responseFormat({
      name: 'adoption',
      schema: z.object({
        pet: z.discriminatedUnion('kind', [
          z.object({kind: z.literal('cat'), lives: z.number()}),
          z.object({kind: z.literal('dog'), good: z.boolean()}),
        ]),
      }),
    });

    expect(format.json_schema.schema?.properties).toStrictEqual({
      pet: {
        anyOf: [
          {
            type: 'object',
            properties: {
              kind: {type: 'string', const: 'cat'},
              lives: {type: 'number'},
            },
            required: ['kind', 'lives'],
            additionalProperties: false,
          },
          {
            type: 'object',
            properties: {
              kind: {type: 'string', const: 'dog'},
              good: {type: 'boolean'},
            },
            required: ['kind', 'good'],
            additionalProperties: false,
          },
        ],
      },
    });
  });

  it('inlines a definition that a reference has keywords next to', () => {
    const place = z.object({city: z.string()}).meta({id: 'Place'});

    const format = responseFormat({
      name: 'trip',
      schema: z.object({
        origin: place,
        destination: place.describe('Where the trip ends.'),
      }),
    });

    const schema = format.json_schema.schema;
    expect(schema?.properties).toStrictEqual({
      origin: {$ref: '#/$defs/Place'},
      destination: {
        type: 'object',
        properties: {city: {type: 'string'}},
        required: ['city'],
        additionalProperties: false,
        description: 'Where the trip ends.',
      },
    });
    expect(schema?.$defs).toStrictEqual({
      Place: {
        type: 'object',
        properties: {city: {type: 'string'}},
        required: ['city'],
        additionalProperties: false,
      },
    });
  });

  it('keeps the reference of a recursive type', () => {
    const format = responseFormat({name: 'category', schema: category});

    expect(format.json_schema.schema).toStrictEqual({
      type: 'object',
      properties: {
        name: {type: 'string'},
        children: {type: 'array', items: {$ref: '#'}},
      },
      required: ['name', 'children'],
      additionalProperties: false,
    });
  });

  it('rejects a schema that JSON Schema cannot describe', () => {
    expect(() =>
      responseFormat({name: 'event', schema: z.object({at: z.date()})}),
    ).toThrow(
      expect.objectContaining({
        name: 'TypeError',
        message: expect.stringMatching(
          /^Cannot describe response format "event": /,
        ) as unknown,
      }) as Error,
    );
  });
});
