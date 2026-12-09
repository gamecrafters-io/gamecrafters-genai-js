# @gamecrafters/genai

One client for chat completions from OpenAI, DeepSeek, Anthropic, and Google,
in the OpenAI format, with functions as tools.

[![npm][npm-shield]][npm-url]
[![Node.js][node-shield]][npm-url]
[![Issues][issues-shield]][issues-url]
[![License][license-shield]][npm-url]

[Usage](#usage) · [Report a bug][new-issue] · [Suggest a feature][new-issue]

1.  [About the project](#about-the-project)
    - [Built with](#built-with)
2.  [Getting started](#getting-started)
    - [Prerequisites](#prerequisites)
    - [Installation](#installation)
3.  [Usage](#usage)
    - [Providers](#providers)
    - [Streaming](#streaming)
    - [Tools](#tools)
    - [Structured outputs](#structured-outputs)
    - [Custom providers](#custom-providers)
4.  [Roadmap](#roadmap)
5.  [Contributing](#contributing)
6.  [Contact](#contact)
7.  [License](#license)

[npm-shield]: https://img.shields.io/npm/v/@gamecrafters/genai.svg?style=for-the-badge
[npm-url]: https://www.npmjs.com/package/@gamecrafters/genai
[node-shield]: https://img.shields.io/node/v/@gamecrafters/genai.svg?style=for-the-badge
[issues-shield]: https://img.shields.io/github/issues/gamecrafters-io/gamecrafters-genai-js.svg?style=for-the-badge
[license-shield]: https://img.shields.io/npm/l/@gamecrafters/genai.svg?style=for-the-badge
[new-issue]: https://github.com/gamecrafters-io/gamecrafters-genai-js/issues/new

## About the project

`@gamecrafters/genai` sends chat completion requests to several LLM providers
through one client. You write each request in OpenAI's chat completions format
and name its model as `<provider>/<model>`, such as `openai/gpt-5-mini`; the
client translates the request for that provider and returns the answer in the
same format, whichever provider gave it. Switching providers is a matter of
changing the model name.

Key features:

- One `create` call for OpenAI, DeepSeek, Anthropic, and Google, with
  messages, parameters, and responses in the OpenAI format.
- Each provider's SDK is an optional peer dependency, imported only when a
  request first uses that provider.
- Streaming with `stream: true`, and options for each request: an abort
  signal, a timeout, and extra headers.
- Tools from functions with arguments described by Zod schemas: the model sees
  JSON Schema, and each call is validated and given its defaults.
- An automatic tool loop: given `max_turns`, a request runs the tool calls that
  the model makes and sends back the results until the model answers.
- Structured outputs: `response_format` asks for an answer in JSON that matches
  a Zod schema or a JSON Schema, in the form that each provider takes.
- The model's reasoning, where the provider returns it, in the message's
  `reasoning_content`.
- Providers of your own, registered by key.

### Built with

- [TypeScript](https://www.typescriptlang.org/)
- [Zod](https://zod.dev/)
- [OpenAI Node.js SDK](https://github.com/openai/openai-node)
- [Anthropic TypeScript SDK](https://github.com/anthropics/anthropic-sdk-typescript)
- [Google Gen AI SDK](https://github.com/googleapis/js-genai)
- [tsdown](https://tsdown.dev/)

## Getting started

### Prerequisites

- Node.js: 26 or later
- An ES module project, since the package has no CommonJS build
- An API key for each provider you use

### Installation

1.  Install the package, Zod to describe tool arguments and structured outputs,
    and the SDK of each provider you use: `openai` for OpenAI and DeepSeek,
    `@anthropic-ai/sdk` for Anthropic, and `@google/genai` for Google.

    ```sh
    npm install @gamecrafters/genai zod openai
    ```

2.  Set the API keys of your providers in the environment.

    ```dotenv
    OPENAI_API_KEY=your_openai_api_key
    DEEPSEEK_API_KEY=your_deepseek_api_key
    ANTHROPIC_API_KEY=your_anthropic_api_key
    GOOGLE_API_KEY=your_google_api_key
    ```

## Usage

Send a chat completion request:

```typescript
import {Client} from '@gamecrafters/genai';

const client = new Client();
const response = await client.chat.completions.create({
  model: 'openai/gpt-5-mini',
  messages: [{role: 'user', content: 'Hello!'}],
});
console.log(response.choices[0]?.message.content);
```

This prints the model's answer, such as `Hello! How can I help you today?`. To
ask another provider, change the model, such as to
`anthropic/claude-sonnet-5-5`. Messages, request parameters such as
`temperature` and `max_tokens`, and the response are all in the OpenAI format.
A second argument takes options for the request: an abort `signal`, a
`timeout` in milliseconds, and extra HTTP `headers`.

### Providers

The client creates each provider on the first request that names it. By
default, a provider reads its base URL, if one is set, and its API key from
the environment:

- `openai`: `OPENAI_BASE_URL` and `OPENAI_API_KEY`
- `deepseek`: `DEEPSEEK_BASE_URL` and `DEEPSEEK_API_KEY`
- `anthropic`: `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY`
- `google`: `GOOGLE_BASE_URL` and `GOOGLE_API_KEY`

To pass the keys yourself, or other options of a provider's constructor, give
the client a configuration for each provider:

```typescript
const client = new Client({
  openai: {apiKey: openaiApiKey},
  anthropic: {apiKey: anthropicApiKey},
});
```

To send a provider's requests to another server, such as a proxy or a gateway
that serves the provider's API, set its `baseURL`:

```typescript
const client = new Client({
  openai: {baseURL: 'https://gateway.example.com/v1', apiKey: openaiApiKey},
  anthropic: {baseURL: 'https://gateway.example.com', apiKey: anthropicApiKey},
});
```

A base URL replaces the provider's default one, so it takes the same form:
`https://api.openai.com/v1` for OpenAI, `https://api.deepseek.com` for
DeepSeek, `https://api.anthropic.com` for Anthropic, and
`https://generativelanguage.googleapis.com` for Google. A `baseURL` in the
configuration takes precedence over the environment variable.

`client.configure` takes the same object later; a provider that was already
created is created again, with the new configuration, by its next request. A
request rejects with a `GenAIError` when the provider's SDK is not installed,
saying what to install, or when the provider fails.

### Streaming

With `stream: true`, `create` resolves to an async iterable of the
completion's chunks, in the OpenAI format:

```typescript
const stream = await client.chat.completions.create({
  model: 'openai/gpt-5-mini',
  messages: [{role: 'user', content: 'Tell me a story.'}],
  stream: true,
});
for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta.content ?? '');
}
```

### Tools

`tool` makes a `Tool` of a function and a Zod object schema of its arguments.
The model sees the schema as JSON Schema, and each call's arguments are
validated against it, with its defaults applied, before the function runs.
Given `tools` and `max_turns`, a request runs the tool calls that the model
makes and sends back the results until the model answers, making at most
`max_turns` requests:

```typescript
import * as z from 'zod';
import {tool} from '@gamecrafters/genai';

const getWeather = tool(({city, days}) => ({city, days, forecast: 'sunny'}), {
  name: 'get_weather',
  description: 'Returns the weather forecast for a city.',
  parameters: z.object({
    city: z.string().describe('The name of the city.'),
    days: z.number().int().min(1).default(1).describe('The number of days.'),
  }),
});

const response = await client.chat.completions.create({
  model: 'openai/gpt-5-mini',
  messages: [{role: 'user', content: 'Is it warm in Paris?'}],
  tools: [getWeather],
  max_turns: 3,
});
console.log(response.choices[0]?.message.content);
```

The function can be async, and the tool's name defaults to the function's
name. The response keeps the earlier responses in `intermediate_responses`,
and its first choice keeps the messages that the loop added to the
conversation in `intermediate_messages`. If the model still calls tools in the
last allowed response, that response comes back with its calls not run.

Without `max_turns`, only the tools' definitions go to the model, and you run
the calls with `Tools`:

```typescript
import {Tools} from '@gamecrafters/genai';
import type {Message} from '@gamecrafters/genai';

const tools = new Tools([getWeather]);
const messages: Message[] = [{role: 'user', content: 'Is it warm in Paris?'}];
const response = await client.chat.completions.create({
  model: 'openai/gpt-5-mini',
  messages,
  tools: [getWeather],
});
const message = response.choices[0]?.message;
if (message) {
  messages.push(message, ...(await tools.executeTools(message.tool_calls)));
}
```

`executeTools` validates the arguments of every call before running any, then
runs the calls concurrently and returns a tool message for each, with the
function's result as JSON. Send `messages` again for the model's answer. A
request's `tools` can also hold tool definitions in the OpenAI format, but only
without `max_turns`, and you run their calls yourself.

### Structured outputs

`response_format` asks the model to answer in JSON. `responseFormat` makes a
response format of a Zod object schema, for an answer that matches the schema,
and the message's content parses with the schema:

```typescript
import * as z from 'zod';
import {responseFormat} from '@gamecrafters/genai';

const capital = z.object({country: z.string(), city: z.string()});

const response = await client.chat.completions.create({
  model: 'openai/gpt-5-mini',
  messages: [{role: 'user', content: 'What is the capital of France?'}],
  response_format: responseFormat({name: 'capital', schema: capital}),
});
const answer = capital.parse(
  JSON.parse(response.choices[0]?.message.content ?? ''),
);
console.log(answer.city);
```

`responseFormat` gives a `json_schema` response format in the OpenAI format,
with the schema as JSON Schema in the strict form of OpenAI's structured
outputs: every property is required, even an optional one, and objects take no
other properties. A nullable property lets the model answer `null`. A schema
that JSON Schema cannot describe, such as a `z.date()`, throws a `TypeError`.

`response_format` also takes a response format in the OpenAI format, such as
`{type: 'json_object'}` for any JSON object, or a `json_schema` format with a
schema that you write. Each provider takes it in its own way:

- OpenAI takes it as is.
- DeepSeek takes JSON objects but no schema, so a `json_schema` format becomes
  `{type: 'json_object'}`, and its schema goes to the model in a system message
  after the conversation. The model follows the schema, but the API does not
  enforce it.
- Anthropic takes the schema of a `json_schema` format as its output format,
  with the keywords that it does not support, such as `minimum`, moved into
  descriptions. Anthropic has no JSON output without a schema, so a
  `json_object` format throws a `TypeError`.
- Google answers with the `application/json` media type, and the schema of a
  `json_schema` format becomes the response JSON schema.

The answer may still not parse, such as when it reaches `max_tokens`, which
makes the choice's `finish_reason` `'length'`.

### Custom providers

`ProviderFactory.registerProvider` adds a provider of your own, or replaces a
built-in one. Its loader runs only when a request first names the provider:

```typescript
import {ProviderFactory} from '@gamecrafters/genai';

ProviderFactory.registerProvider('local', async () => {
  const {LocalProvider} = await import('./local-provider.js');
  return LocalProvider;
});
```

`LocalProvider` extends `Provider` and implements `chatCompletionsCreate`, and
`chatCompletionsCreateStream` if it can stream. Requests then name its models
as `local/<model>`.

## Roadmap

Track planned work and known problems in the [issue tracker][issues-url].

## Contributing

Use issues to discuss bugs and proposals. To submit a code change:

1.  Fork the repository.
2.  Create a branch: `git checkout -b feature/feature-name`.
3.  Make your changes, then run the checks from the repository root:
    `npm install`, `npm run build`, `npm run typecheck`, `npm run lint`,
    `npm test`, and `npm run prettier`.
4.  Commit your changes: `git commit -m "feat: Describe the change"`.
5.  Push your branch: `git push origin feature/feature-name`.
6.  Open a pull request describing the change and how you verified it.

The live tests in `tests/integration` run only for the providers whose API keys
are set. `GENAI_TEST_<PROVIDER>_MODEL`, such as `GENAI_TEST_OPENAI_MODEL`,
overrides the model they use, and `npm run test:unit` leaves them out.

## Contact

GameCrafters: [support@gamecrafters.io](mailto:support@gamecrafters.io)

## License

This project is licensed under the MIT License.

[issues-url]: https://github.com/gamecrafters-io/gamecrafters-genai-js/issues
