export type ChatContext = { document_id?: string | null } & Record<string, unknown>;

export type ChatResult = {
  outcome: string;
  reason?: string | null;
  clarification?: string | null;
  context?: ChatContext;
};
type Update = { type: 'progress'; stage: string } | { type: 'delta'; text: string };

export class ChatRequestError extends Error {}

export async function readChatStream(response: Response, update: (event: Update) => void): Promise<ChatResult> {
  if (response.status === 422) throw new ChatRequestError('The question or selection was invalid.');
  if (response.status === 503) throw new ChatRequestError('Conduit is busy. Try again when the current run finishes.');
  if (!response.ok || !response.body || !response.headers.get('content-type')?.startsWith('application/x-ndjson')) {
    throw new ChatRequestError('Conduit could not start the request.');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let buffer = '';
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) throw new Error('Stream ended before a terminal event.');
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event?.type === 'final' || event?.type === 'error') {
          const result: ChatResult | undefined = event.result;
          if (typeof result?.outcome !== 'string'
            || [result.reason, result.clarification].some(value => value != null && typeof value !== 'string')
            || (result.context != null && (typeof result.context !== 'object' || Array.isArray(result.context)))) {
            throw new Error('Invalid terminal chat event.');
          }
          return result;
        }
        if (event?.type === 'progress' && typeof event.stage === 'string') {
          update({ type: 'progress', stage: event.stage });
        } else if (event?.type === 'delta' && typeof event.text === 'string') {
          update({ type: 'delta', text: event.text });
        } else {
          throw new Error('Invalid chat event.');
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}
