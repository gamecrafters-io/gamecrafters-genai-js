import {describe, expect, it} from 'vitest';
import {
  GenAIError,
  clientCreationError,
  errorMessage,
  requestError,
} from '../../src/errors.js';

describe('GenAIError', () => {
  it('keeps the provider and the cause', () => {
    const cause = new Error('Rate limited.');

    const error = new GenAIError('The request failed.', {
      provider: 'openai',
      cause,
    });

    expect(error).toBeInstanceOf(Error);
    expect(error.name).toBe('GenAIError');
    expect(error.message).toBe('The request failed.');
    expect(error.provider).toBe('openai');
    expect(error.cause).toBe(cause);
  });

  it('has no provider or cause unless given', () => {
    const error = new GenAIError('The request failed.');

    expect(error.provider).toBeUndefined();
    expect(error).not.toHaveProperty('cause');
  });
});

describe('requestError', () => {
  it('names the provider and keeps the SDK error as the cause', () => {
    const cause = new Error('Timed out.');

    const error = requestError('DeepSeek', 'deepseek', cause);

    expect(error).toBeInstanceOf(GenAIError);
    expect(error.message).toBe('The DeepSeek request failed: Timed out.');
    expect(error.provider).toBe('deepseek');
    expect(error.cause).toBe(cause);
  });
});

describe('clientCreationError', () => {
  it('names the provider and keeps the SDK error as the cause', () => {
    const cause = new Error('No API key.');

    const error = clientCreationError('DeepSeek', 'deepseek', cause);

    expect(error).toBeInstanceOf(GenAIError);
    expect(error.message).toBe(
      'Could not create the DeepSeek client: No API key.',
    );
    expect(error.provider).toBe('deepseek');
    expect(error.cause).toBe(cause);
  });
});

describe('errorMessage', () => {
  it('returns the message of an error', () => {
    expect(errorMessage(new TypeError('Bad input.'))).toBe('Bad input.');
  });

  it('returns any other value as a string', () => {
    expect(errorMessage('Aborted.')).toBe('Aborted.');
    expect(errorMessage(404)).toBe('404');
  });
});
