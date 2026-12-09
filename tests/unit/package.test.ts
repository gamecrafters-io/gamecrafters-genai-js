import {expect, expectTypeOf, it, vi} from 'vitest';
import type * as client from '../../src/client.js';
import type * as errors from '../../src/errors.js';
import type * as chat from '../../src/framework/chat.js';
import type * as genai from '../../src/index.js';
import type * as provider from '../../src/provider.js';
import type * as structuredOutput from '../../src/utilities/structured_output.js';
import type * as tooling from '../../src/utilities/tooling.js';

// Stands in for an install without the optional provider SDKs: loading any of
// them fails the import.
vi.mock('openai', () => {
  throw new Error('Importing the package loaded openai.');
});
vi.mock('@anthropic-ai/sdk', () => {
  throw new Error('Importing the package loaded @anthropic-ai/sdk.');
});
vi.mock('@google/genai', () => {
  throw new Error('Importing the package loaded @google/genai.');
});

it('imports without loading any provider SDK', async () => {
  await expect(import('../../src/index.js')).resolves.toBeDefined();
});

it('exports the public classes and functions', async () => {
  const index = await import('../../src/index.js');
  const clientModule = await import('../../src/client.js');
  const errorsModule = await import('../../src/errors.js');
  const providerModule = await import('../../src/provider.js');
  const structuredOutputModule =
    await import('../../src/utilities/structured_output.js');
  const toolingModule = await import('../../src/utilities/tooling.js');

  expect(Object.keys(index).sort()).toEqual([
    'Client',
    'GenAIError',
    'Provider',
    'ProviderFactory',
    'Tool',
    'Tools',
    'responseFormat',
    'tool',
  ]);
  expect(index.Client).toBe(clientModule.Client);
  expect(index.GenAIError).toBe(errorsModule.GenAIError);
  expect(index.Provider).toBe(providerModule.Provider);
  expect(index.ProviderFactory).toBe(providerModule.ProviderFactory);
  expect(index.Tool).toBe(toolingModule.Tool);
  expect(index.Tools).toBe(toolingModule.Tools);
  expect(index.responseFormat).toBe(structuredOutputModule.responseFormat);
  expect(index.tool).toBe(toolingModule.tool);
});

it('exports the public types', () => {
  expectTypeOf<genai.Chat>().toEqualTypeOf<client.Chat>();
  expectTypeOf<genai.Completions>().toEqualTypeOf<client.Completions>();
  expectTypeOf<genai.ProviderConfigs>().toEqualTypeOf<client.ProviderConfigs>();
  expectTypeOf<genai.GenAIErrorOptions>().toEqualTypeOf<errors.GenAIErrorOptions>();
  expectTypeOf<genai.ProviderClass>().toEqualTypeOf<provider.ProviderClass>();
  expectTypeOf<genai.ProviderConfig>().toEqualTypeOf<provider.ProviderConfig>();
  expectTypeOf<genai.ProviderLoader>().toEqualTypeOf<provider.ProviderLoader>();
  expectTypeOf<genai.ChatCompletion>().toEqualTypeOf<chat.ChatCompletion>();
  expectTypeOf<genai.ChatCompletionChunk>().toEqualTypeOf<chat.ChatCompletionChunk>();
  expectTypeOf<genai.ChatCompletionMessage>().toEqualTypeOf<chat.ChatCompletionMessage>();
  expectTypeOf<genai.ChatCompletionMessageToolCall>().toEqualTypeOf<chat.ChatCompletionMessageToolCall>();
  expectTypeOf<genai.ChatCompletionRequest>().toEqualTypeOf<chat.ChatCompletionRequest>();
  expectTypeOf<genai.ChatCompletionTool>().toEqualTypeOf<chat.ChatCompletionTool>();
  expectTypeOf<genai.Choice>().toEqualTypeOf<chat.Choice>();
  expectTypeOf<genai.ChoiceDelta>().toEqualTypeOf<chat.ChoiceDelta>();
  expectTypeOf<genai.ChoiceDeltaFunction>().toEqualTypeOf<chat.ChoiceDeltaFunction>();
  expectTypeOf<genai.ChoiceDeltaToolCall>().toEqualTypeOf<chat.ChoiceDeltaToolCall>();
  expectTypeOf<genai.CompletionTokensDetails>().toEqualTypeOf<chat.CompletionTokensDetails>();
  expectTypeOf<genai.CompletionUsage>().toEqualTypeOf<chat.CompletionUsage>();
  expectTypeOf<genai.ContentPart>().toEqualTypeOf<chat.ContentPart>();
  expectTypeOf<genai.FunctionCall>().toEqualTypeOf<chat.FunctionCall>();
  expectTypeOf<genai.FunctionDefinition>().toEqualTypeOf<chat.FunctionDefinition>();
  expectTypeOf<genai.ImageUrlContentPart>().toEqualTypeOf<chat.ImageUrlContentPart>();
  expectTypeOf<genai.Message>().toEqualTypeOf<chat.Message>();
  expectTypeOf<genai.PromptTokensDetails>().toEqualTypeOf<chat.PromptTokensDetails>();
  expectTypeOf<genai.ProviderRequestParams>().toEqualTypeOf<chat.ProviderRequestParams>();
  expectTypeOf<genai.RequestOptions>().toEqualTypeOf<chat.RequestOptions>();
  expectTypeOf<genai.ResponseFormat>().toEqualTypeOf<chat.ResponseFormat>();
  expectTypeOf<genai.ResponseFormatJsonObject>().toEqualTypeOf<chat.ResponseFormatJsonObject>();
  expectTypeOf<genai.ResponseFormatJsonSchema>().toEqualTypeOf<chat.ResponseFormatJsonSchema>();
  expectTypeOf<genai.ResponseFormatText>().toEqualTypeOf<chat.ResponseFormatText>();
  expectTypeOf<genai.Role>().toEqualTypeOf<chat.Role>();
  expectTypeOf<genai.StreamChoice>().toEqualTypeOf<chat.StreamChoice>();
  expectTypeOf<genai.TextContentPart>().toEqualTypeOf<chat.TextContentPart>();
  expectTypeOf<genai.ToolChoice>().toEqualTypeOf<chat.ToolChoice>();
  expectTypeOf<genai.ResponseFormatOptions>().toEqualTypeOf<structuredOutput.ResponseFormatOptions>();
  expectTypeOf<genai.ToolOptions>().toEqualTypeOf<tooling.ToolOptions>();
});
