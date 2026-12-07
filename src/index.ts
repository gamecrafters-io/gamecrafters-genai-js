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
 *   model: 'anthropic:claude-sonnet-4-5',
 *   messages: [{role: 'user', content: 'Hello!'}],
 * });
 * console.log(response.choices[0]?.message.content);
 * ```
 *
 * Each provider's SDK is an optional peer dependency, such as `openai`, and
 * is imported only when a client first uses that provider.
 */

export {Client} from './client.js';
export type {Chat, Completions, ProviderConfigs} from './client.js';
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
  Role,
  StreamChoice,
  TextContentPart,
  ToolChoice,
} from './framework/index.js';
export {LLMError, Provider, ProviderFactory} from './provider.js';
export type {
  LLMErrorOptions,
  ProviderClass,
  ProviderConfig,
  ProviderLoader,
} from './provider.js';
