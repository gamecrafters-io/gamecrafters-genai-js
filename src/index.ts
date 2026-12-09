/**
 * @fileoverview GameCrafters GenAI: unified multi-provider LLM access and tool
 * execution.
 *
 * `Client` sends chat completion requests in the OpenAI format to any
 * supported provider and returns the completions in the same format,
 * whichever provider answered:
 *
 * ```ts
 * import {Client} from '@gamecrafters/genai';
 *
 * const client = new Client();
 * const response = await client.chat.completions.create({
 *   model: 'anthropic/claude-sonnet-4-5',
 *   messages: [{role: 'user', content: 'Hello!'}],
 * });
 * console.log(response.choices[0]?.message.content);
 * ```
 *
 * Each provider's SDK is an optional peer dependency, such as `openai`, and
 * is imported only when a client first uses that provider.
 *
 * `tool` makes a `Tool` of a function and a Zod schema of its arguments. Given
 * `Tool`s and a `max_turns`, a request runs the model's tool calls until the
 * model answers:
 *
 * ```ts
 * const getWeather = tool(({city}) => ({city, forecast: 'sunny'}), {
 *   name: 'get_weather',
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
 * A request's `response_format`, such as one that `responseFormat` makes of a
 * Zod schema, asks the model for an answer in JSON that matches a schema.
 */

export {Client} from './client.js';
export type {Chat, Completions, ProviderConfigs} from './client.js';
export {GenAIError} from './errors.js';
export type {GenAIErrorOptions} from './errors.js';
export type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionMessage,
  ChatCompletionMessageToolCall,
  ChatCompletionRequest,
  ChatCompletionTool,
  Choice,
  ChoiceDelta,
  ChoiceDeltaFunction,
  ChoiceDeltaToolCall,
  CompletionTokensDetails,
  CompletionUsage,
  ContentPart,
  FunctionCall,
  FunctionDefinition,
  ImageUrlContentPart,
  Message,
  PromptTokensDetails,
  ProviderRequestParams,
  RequestOptions,
  ResponseFormat,
  ResponseFormatJsonObject,
  ResponseFormatJsonSchema,
  ResponseFormatText,
  Role,
  StreamChoice,
  TextContentPart,
  ToolChoice,
} from './framework/index.js';
export {Provider, ProviderFactory} from './provider.js';
export type {
  ProviderClass,
  ProviderConfig,
  ProviderLoader,
} from './provider.js';
export {Tool, Tools, responseFormat, tool} from './utilities/index.js';
export type {ResponseFormatOptions, ToolOptions} from './utilities/index.js';
