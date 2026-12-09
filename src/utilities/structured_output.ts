/**
 * @fileoverview Structured outputs: answers in JSON that match a schema.
 *
 * A request's `response_format` asks the model for an answer in a format. In
 * the OpenAI format, `{type: 'json_object'}` asks for a JSON object, and a
 * `json_schema` format for a JSON object that matches its schema.
 * `responseFormat` makes a `json_schema` format of a Zod schema, with the
 * schema as JSON Schema in the strict form of OpenAI's structured outputs, so
 * the answer parses with the Zod schema:
 *
 * ```ts
 * const Rating = z.object({score: z.number(), reason: z.string()});
 * const response = await client.chat.completions.create({
 *   model: 'openai/gpt-5-mini',
 *   messages: [{role: 'user', content: 'Rate this answer: ...'}],
 *   response_format: responseFormat({name: 'rating', schema: Rating}),
 * });
 * const rating = Rating.parse(
 *   JSON.parse(response.choices[0]?.message.content ?? ''),
 * );
 * ```
 *
 * Each provider takes the format in its own way: OpenAI as it is, DeepSeek as
 * a JSON object with the schema in an instruction, Anthropic as an output
 * format, and Google as a response schema.
 */

import * as z from 'zod';
import {errorMessage} from '../errors.js';
import type {ResponseFormatJsonSchema} from '../framework/chat.js';
import {isRecord} from '../framework/converter.js';

/** The start of a reference to one of a schema's `$defs`. */
const DEFINITIONS_PREFIX = '#/$defs/';
/** The keywords whose value is a schema. */
const SCHEMA_KEYWORDS: ReadonlySet<string> = new Set([
  'additionalProperties',
  'items',
]);
/** The keywords whose value is a list of schemas. */
const SCHEMA_LIST_KEYWORDS: ReadonlySet<string> = new Set([
  'allOf',
  'anyOf',
  'oneOf',
  'prefixItems',
]);
/** The keywords whose value is an object of schemas. */
const SCHEMA_MAPPING_KEYWORDS: ReadonlySet<string> = new Set([
  '$defs',
  'properties',
]);
/** The keywords that a response format's schema leaves out. */
const DROPPED_KEYWORDS: ReadonlySet<string> = new Set(['$schema']);

/** Options for `responseFormat`. */
export interface ResponseFormatOptions {
  /**
   * The name of the format, of letters, digits, underscores, and dashes, at
   * most 64 characters.
   */
  name: string;
  /** Tells the model what the answer is for. */
  description?: string;
  /**
   * The schema of the answer, which the model gets as JSON Schema, and which
   * parses the answer.
   */
  schema: z.ZodObject;
}

/**
 * Makes a strict `json_schema` response format of a Zod schema.
 *
 * ```ts
 * const format = responseFormat({
 *   name: 'capital',
 *   schema: z.object({country: z.string(), city: z.string()}),
 * });
 * ```
 *
 * The schema becomes JSON Schema in the strict form of OpenAI's structured
 * outputs: every property is required, even an optional one, and objects take
 * no other properties. A nullable property lets the model answer `null`.
 * Throws a `TypeError` if JSON Schema cannot describe the schema, such as a
 * `z.date()`.
 *
 * @param options The name, description, and schema of the format.
 * @return The response format.
 */
export function responseFormat(
  options: ResponseFormatOptions,
): ResponseFormatJsonSchema {
  const {name, description, schema} = options;
  let jsonSchema: Record<string, unknown>;
  try {
    jsonSchema = z.toJSONSchema(schema, {io: 'input'});
  } catch (error) {
    throw new TypeError(
      `Cannot describe response format "${name}": ${errorMessage(error)}`,
      {cause: error},
    );
  }
  const definitions = isRecord(jsonSchema.$defs) ? jsonSchema.$defs : {};
  return {
    type: 'json_schema',
    json_schema: {
      name,
      ...(description === undefined ? {} : {description}),
      schema: strictSchema(jsonSchema, definitions, []),
      strict: true,
    },
  };
}

/**
 * Returns a copy of a JSON Schema in the strict form of structured outputs.
 *
 * Every object lists all its properties as required and, unless the schema
 * sets `additionalProperties`, gets `additionalProperties: false`; a nullable
 * property keeps its null type, so the model can answer null for it. A
 * reference with other keywords next to it becomes the definition it points
 * to, with those keywords; `oneOf` becomes `anyOf`; and a null default is
 * left out.
 *
 * @param schema The schema.
 * @param definitions The definitions that references name.
 * @param expanding The names of the definitions being inlined around the
 *     schema.
 */
function strictSchema(
  schema: Readonly<Record<string, unknown>>,
  definitions: Readonly<Record<string, unknown>>,
  expanding: readonly string[],
): Record<string, unknown> {
  const {$ref: reference, ...siblings} = schema;
  if (
    typeof reference === 'string' &&
    reference.startsWith(DEFINITIONS_PREFIX) &&
    Object.keys(siblings).length > 0
  ) {
    const name = reference.slice(DEFINITIONS_PREFIX.length);
    const definition = Object.hasOwn(definitions, name)
      ? definitions[name]
      : undefined;
    // Strict mode takes no keywords next to a reference, but a recursive type
    // cannot be inlined into itself, so its reference stays.
    if (isRecord(definition) && !expanding.includes(name)) {
      return strictSchema({...definition, ...siblings}, definitions, [
        ...expanding,
        name,
      ]);
    }
  }
  const strict = (value: unknown): unknown =>
    isRecord(value) ? strictSchema(value, definitions, expanding) : value;
  const converted: Record<string, unknown> = {};
  for (const [keyword, value] of Object.entries(schema)) {
    if (
      DROPPED_KEYWORDS.has(keyword) ||
      (keyword === 'default' && value === null)
    ) {
      continue;
    }
    // Zod writes discriminated unions as oneOf, which strict mode does not
    // take; each branch's literal discriminator keeps them exclusive anyway.
    const key = keyword === 'oneOf' && !('anyOf' in schema) ? 'anyOf' : keyword;
    if (SCHEMA_KEYWORDS.has(keyword)) {
      converted[key] = strict(value);
    } else if (SCHEMA_LIST_KEYWORDS.has(keyword) && Array.isArray(value)) {
      converted[key] = value.map(strict);
    } else if (SCHEMA_MAPPING_KEYWORDS.has(keyword) && isRecord(value)) {
      converted[key] = Object.fromEntries(
        Object.entries(value).map(([name, item]) => [name, strict(item)]),
      );
    } else {
      converted[key] = value;
    }
  }
  if (converted.type === 'object' && !('additionalProperties' in converted)) {
    converted.additionalProperties = false;
  }
  if (isRecord(converted.properties)) {
    converted.required = Object.keys(converted.properties);
  }
  return converted;
}
