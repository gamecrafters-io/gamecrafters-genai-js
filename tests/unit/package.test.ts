import {expect, it, vi} from 'vitest';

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
