/**
 * @fileoverview Tools that a model can call, and the running of their calls.
 *
 * `tool` makes a `Tool` of a function and a Zod schema of its arguments. A
 * `Tool` is a tool definition in the OpenAI format, whose parameters are the
 * schema as JSON Schema in a form that every provider accepts, so it goes into
 * a request's `tools` as it is. With `max_turns`, the client runs the model's
 * calls of the tool until the model answers:
 *
 * ```ts
 * const getWeather = tool(({city}) => ({city, forecast: 'sunny'}), {
 *   name: 'get_weather',
 *   description: 'Returns the current weather in a city.',
 *   parameters: z.object({city: z.string()}),
 * });
 * const response = await client.chat.completions.create({
 *   model: 'openai/gpt-5-mini',
 *   messages: [{role: 'user', content: 'Is it warm in Paris?'}],
 *   tools: [getWeather],
 *   max_turns: 3,
 * });
 * ```
 *
 * Without `max_turns`, the caller runs the calls, for example with
 * `Tools.executeTools`.
 */

import * as z from 'zod';
import type {
  ChatCompletionMessageToolCall,
  ChatCompletionTool,
  FunctionDefinition,
  Message,
} from '../framework/chat.js';
import {isRecord, parseArguments} from '../framework/converter.js';

/** The start of a reference to one of a schema's `$defs`. */
const DEFINITIONS_PREFIX = '#/$defs/';
/** The keywords whose value is a schema. */
const SCHEMA_KEYWORDS: ReadonlySet<string> = new Set([
  'additionalItems',
  'additionalProperties',
  'contains',
  'else',
  'if',
  'items',
  'not',
  'propertyNames',
  'then',
  'unevaluatedItems',
  'unevaluatedProperties',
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
  'dependentSchemas',
  'patternProperties',
  'properties',
]);
/** The keywords that tool parameters leave out once references are inlined. */
const DROPPED_KEYWORDS: ReadonlySet<string> = new Set(['$defs', '$schema']);

/** Options for a `Tool`. */
export interface ToolOptions<Schema extends z.ZodObject = z.ZodObject> {
  /**
   * The name the model calls the tool by. Defaults to the name of the
   * function, which an anonymous function lacks.
   */
  name?: string;
  /** Tells the model what the tool does and when to call it. */
  description?: string;
  /**
   * The schema of the arguments object. The model gets it as JSON Schema, and
   * it validates the arguments of each call, applying its defaults, before the
   * function gets them.
   */
  parameters: Schema;
}

/**
 * A function that a model can call, with the Zod schema of its arguments.
 *
 * A `Tool` is also a tool definition in the OpenAI format, so it goes into a
 * request's `tools` as it is, along with tool definitions without a function.
 * Make one with `tool`.
 */
export class Tool<
  Schema extends z.ZodObject = z.ZodObject,
  Result = unknown,
> implements ChatCompletionTool {
  /** The type of the tool, always `function`. */
  readonly type = 'function';
  /** The function as the model sees it, with the schema as JSON Schema. */
  readonly function: FunctionDefinition;
  /** The schema that validates the arguments of each call. */
  readonly parameters: Schema;

  /**
   * Throws a `TypeError` if the tool has no name, or if JSON Schema cannot
   * describe its parameters, such as a `z.date()` or a recursive type.
   *
   * @param func Runs a call of the tool with its validated arguments, and
   *     returns the result for the model, or a promise of it.
   * @param options The name, description, and parameters of the tool.
   */
  constructor(
    readonly func: (args: z.output<Schema>) => Result,
    options: ToolOptions<Schema>,
  ) {
    const {name = func.name, description, parameters} = options;
    if (!name) {
      throw new TypeError(
        'A tool needs a name: pass options.name for an anonymous function.',
      );
    }
    this.function = {
      name,
      ...(description === undefined ? {} : {description}),
      parameters: toolParameters(name, parameters),
    };
    this.parameters = parameters;
  }

  /** Returns the tool definition, which `JSON.stringify` serializes. */
  toJSON(): ChatCompletionTool {
    return {type: this.type, function: structuredClone(this.function)};
  }
}

/**
 * Makes a `Tool` of a function and the schema of its arguments, from which
 * the function's arguments get their type.
 *
 * ```ts
 * const add = tool(({a, b}) => a + b, {
 *   name: 'add',
 *   description: 'Adds two numbers.',
 *   parameters: z.object({a: z.number(), b: z.number()}),
 * });
 * ```
 *
 * Throws a `TypeError` if the tool has no name, or if JSON Schema cannot
 * describe its parameters.
 *
 * @param func Runs a call of the tool with its validated arguments, and
 *     returns the result for the model, or a promise of it.
 * @param options The name, which defaults to the function's, description,
 *     and parameters of the tool.
 * @return The tool.
 */
export function tool<Schema extends z.ZodObject, Result>(
  func: (args: z.output<Schema>) => Result,
  options: ToolOptions<Schema>,
): Tool<Schema, Result> {
  return new Tool(func, options);
}

/** A tool call whose arguments are validated, ready to run. */
interface PreparedCall {
  /** The tool call. */
  toolCall: ChatCompletionMessageToolCall;
  /** The tool that runs the call. */
  tool: Tool;
  /** The validated arguments, with the schema's defaults applied. */
  args: z.output<z.ZodObject>;
}

/**
 * The tools of a request: it gives their definitions, and runs the model's
 * calls of the tools that have a function.
 *
 * ```ts
 * const tools = new Tools([getWeather]);
 * const response = await client.chat.completions.create({
 *   model: 'openai/gpt-5-mini',
 *   messages,
 *   tools: tools.definitions(),
 * });
 * const toolMessages = await tools.executeTools(
 *   response.choices[0]?.message.tool_calls,
 * );
 * ```
 */
export class Tools {
  /** The tools in the order given, with copies of the plain definitions. */
  private readonly tools: ChatCompletionTool[] = [];
  /** The tools that have a function, by name. */
  private readonly runnableTools = new Map<string, Tool>();

  /**
   * Throws a `TypeError` if a tool is not an object, or if two tools have the
   * same name.
   *
   * @param tools `Tool`s, and tool definitions without a function, which are
   *     copied. A definition of a provider's own tool, such as Gemini's
   *     `{googleSearch: {}}`, goes to the provider as it is.
   */
  constructor(tools: Iterable<ChatCompletionTool> = []) {
    const names = new Set<string>();
    for (const tool of tools) {
      if (!isRecord(tool)) {
        throw new TypeError(
          'A tool must be a Tool, made with tool(), or a tool definition ' +
            `object, got ${tool === null ? 'null' : typeof tool}.`,
        );
      }
      const name = functionName(tool);
      if (name !== undefined) {
        if (names.has(name)) {
          throw new TypeError(`More than one tool is named "${name}".`);
        }
        names.add(name);
      }
      if (isTool(tool)) {
        this.tools.push(tool);
        this.runnableTools.set(tool.function.name, tool);
      } else {
        this.tools.push(structuredClone(tool));
      }
    }
  }

  /** Returns copies of the tool definitions, in the order given. */
  definitions(): ChatCompletionTool[] {
    return this.tools.map((tool) =>
      isTool(tool) ? tool.toJSON() : structuredClone(tool),
    );
  }

  /**
   * Runs tool calls and returns the tool messages that answer them.
   *
   * The arguments of every call are validated, which applies the schemas'
   * defaults, before any call runs; then the calls run concurrently. The
   * promise rejects with a `TypeError` if no tool with a function has a call's
   * name, if a call's arguments are invalid, or if JSON cannot represent a
   * result, and with the error of a function that fails.
   *
   * @param toolCalls The tool calls of a model's message, if any.
   * @return A tool message for each call, in the order of the calls, whose
   *     content is the function's result as JSON.
   */
  async executeTools(
    toolCalls: readonly ChatCompletionMessageToolCall[] | null | undefined,
  ): Promise<Message[]> {
    const calls: PreparedCall[] = [];
    for (const toolCall of toolCalls ?? []) {
      calls.push(await this.prepare(toolCall));
    }
    return Promise.all(
      calls.map(async ({toolCall, tool, args}): Promise<Message> => {
        const {name} = toolCall.function;
        return {
          role: 'tool',
          tool_call_id: toolCall.id,
          name,
          content: resultContent(name, await tool.func(args)),
        };
      }),
    );
  }

  /**
   * Returns the tool that runs a call, with the call's validated arguments.
   * Rejects with a `TypeError` if no tool with a function has the call's
   * name, or if the arguments are invalid.
   */
  private async prepare(
    toolCall: ChatCompletionMessageToolCall,
  ): Promise<PreparedCall> {
    const {name, arguments: encodedArgs} = toolCall.function;
    const tool = this.runnableTools.get(name);
    if (tool === undefined) {
      throw new TypeError(
        `Cannot run tool "${name}": no function of these tools has that name.`,
      );
    }
    let args: Record<string, unknown>;
    try {
      args = parseArguments(encodedArgs);
    } catch (error) {
      throw new TypeError(
        `Invalid arguments for tool "${name}": ${errorMessage(error)}`,
        {cause: error},
      );
    }
    const result = await tool.parameters.safeParseAsync(args);
    if (!result.success) {
      throw new TypeError(
        `Invalid arguments for tool "${name}":\n` +
          z.prettifyError(result.error),
        {cause: result.error},
      );
    }
    return {toolCall, tool, args: result.data};
  }
}

/** Returns whether `value` is a `Tool`, which has a function. */
function isTool(value: unknown): value is Tool {
  return value instanceof Tool;
}

/** Returns the name of a function tool, or undefined for another tool. */
function functionName(tool: Record<string, unknown>): string | undefined {
  const {type, function: definition} = tool;
  if (type !== 'function' || !isRecord(definition)) {
    return undefined;
  }
  return typeof definition.name === 'string' ? definition.name : undefined;
}

/**
 * Returns the JSON Schema of a tool's parameters, in a form that every
 * provider accepts: without references, with `oneOf` as `anyOf`, and with
 * nullable types as the types they make nullable. Throws a `TypeError` if
 * JSON Schema cannot describe the parameters.
 */
function toolParameters(
  name: string,
  parameters: z.ZodObject,
): Record<string, unknown> {
  try {
    const schema = z.toJSONSchema(parameters, {io: 'input'});
    const definitions = isRecord(schema.$defs) ? schema.$defs : {};
    return normalizeSchema(schema, definitions, []);
  } catch (error) {
    throw new TypeError(
      `Cannot describe the parameters of tool "${name}": ${errorMessage(error)}`,
      {cause: error},
    );
  }
}

/**
 * Returns a copy of a schema with its references inlined, `oneOf` as `anyOf`,
 * and the null type left out of nullable types. Throws a `TypeError` for a
 * recursive type, which inlining cannot end.
 *
 * @param schema The schema.
 * @param definitions The definitions that references name.
 * @param expanding The references being inlined, outermost first.
 */
function normalizeSchema(
  schema: Readonly<Record<string, unknown>>,
  definitions: Readonly<Record<string, unknown>>,
  expanding: readonly string[],
): Record<string, unknown> {
  const {$ref: reference, ...siblings} = schema;
  if (typeof reference === 'string') {
    const definition = resolveReference(reference, definitions, expanding);
    return normalizeSchema({...definition, ...siblings}, definitions, [
      ...expanding,
      reference,
    ]);
  }
  const normalize = (value: unknown): unknown =>
    isRecord(value) ? normalizeSchema(value, definitions, expanding) : value;
  const normalized: Record<string, unknown> = {};
  for (const [keyword, value] of Object.entries(schema)) {
    if (DROPPED_KEYWORDS.has(keyword)) {
      continue;
    }
    // OpenAI's strict mode and Gemini take anyOf but not oneOf.
    const key = keyword === 'oneOf' && !('anyOf' in schema) ? 'anyOf' : keyword;
    if (SCHEMA_KEYWORDS.has(keyword)) {
      normalized[key] = normalize(value);
    } else if (SCHEMA_LIST_KEYWORDS.has(keyword) && Array.isArray(value)) {
      normalized[key] = value.map(normalize);
    } else if (SCHEMA_MAPPING_KEYWORDS.has(keyword) && isRecord(value)) {
      normalized[key] = Object.fromEntries(
        Object.entries(value).map(([name, item]) => [name, normalize(item)]),
      );
    } else {
      normalized[key] = value;
    }
  }
  return withoutNullBranch(withoutNullType(normalized));
}

/**
 * Returns the definition that a reference names. Throws a `TypeError` if the
 * reference is inside the schema it names, which makes a recursive type, or
 * if it names no definition.
 */
function resolveReference(
  reference: string,
  definitions: Readonly<Record<string, unknown>>,
  expanding: readonly string[],
): Record<string, unknown> {
  if (reference === '#' || expanding.includes(reference)) {
    throw new TypeError('Recursive types are not supported.');
  }
  const name = reference.startsWith(DEFINITIONS_PREFIX)
    ? reference.slice(DEFINITIONS_PREFIX.length)
    : undefined;
  const definition =
    name !== undefined && Object.hasOwn(definitions, name)
      ? definitions[name]
      : undefined;
  if (!isRecord(definition)) {
    throw new TypeError(`Cannot resolve the reference "${reference}".`);
  }
  return definition;
}

/**
 * Returns a schema with the null type left out of its list of types. The one
 * type left becomes the type; several become `anyOf` branches, since Gemini
 * takes one type per schema.
 */
function withoutNullType(
  schema: Record<string, unknown>,
): Record<string, unknown> {
  const {type, ...others} = schema;
  if (!Array.isArray(type)) {
    return schema;
  }
  const types: unknown[] = type.filter((item) => item !== 'null');
  if (types.length === 1) {
    return {...schema, type: types[0]};
  }
  if (types.length === 0 || 'anyOf' in others) {
    return schema;
  }
  return {...others, anyOf: types.map((item) => ({type: item}))};
}

/**
 * Returns a schema without the null branches of its `anyOf`. One branch left
 * becomes the schema, with the schema's other keywords.
 */
function withoutNullBranch(
  schema: Record<string, unknown>,
): Record<string, unknown> {
  const {anyOf, ...others} = schema;
  if (!Array.isArray(anyOf)) {
    return schema;
  }
  const branches: unknown[] = anyOf.filter((branch) => !isNullSchema(branch));
  if (branches.length === 0 || branches.length === anyOf.length) {
    return schema;
  }
  const [branch] = branches;
  if (branches.length > 1 || !isRecord(branch)) {
    return {...others, anyOf: branches};
  }
  return {...branch, ...others};
}

/** Returns whether `schema` is `{type: 'null'}`. */
function isNullSchema(schema: unknown): boolean {
  return (
    isRecord(schema) &&
    schema.type === 'null' &&
    Object.keys(schema).length === 1
  );
}

/**
 * Returns a function's result as the content of a tool message: as JSON, or
 * `null` for a result that JSON leaves out, such as undefined. Throws a
 * `TypeError` if JSON cannot represent the result.
 */
function resultContent(name: string, result: unknown): string {
  try {
    return JSON.stringify(result) ?? 'null';
  } catch (error) {
    throw new TypeError(
      `Cannot serialize the result of tool "${name}" as JSON: ` +
        errorMessage(error),
      {cause: error},
    );
  }
}

/** Returns the message of an error, or the value as a string. */
function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
