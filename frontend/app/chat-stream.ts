export type ChatContext = { document_id?: string | null } & Record<string, unknown>;

export type Source = { citation_id: string; account_id: string; title: string; source_date: string };
type Claim = { text: string; citations: string[] };
type Action = { task: string; owner: string | null; due_date: string | null; completion: boolean | null;
  citations: string[] };
type Cell = string | number | boolean | null;
type Answer =
  | { workflow: 'summary'; summary: { facts: Claim[]; concerns: Claim[]; actions: Action[] } }
  | { workflow: 'rag'; answer: { claims: Claim[]; missing_evidence: string | null } }
  | { workflow: 'sql'; sql: string; row_meaning: string; scope_note?: string;
    columns: { name: string; type_oid?: number }[]; rows: Cell[][]; truncated: boolean };

export type Execution = {
  request_seconds?: number | null;
  generation_attempts?: { attempt_id: string; model_seconds?: number | null;
    usage_metadata?: { input_tokens?: number; output_tokens?: number; total_tokens?: number } | null }[];
  embedding?: { attempts?: number; seconds?: number; input_tokens?: number | null };
  retrieval?: { seconds?: number; reference_date?: string; sources?: Source[] };
};

export type ChatResult = {
  reason?: string | null;
  clarification?: string | null;
  context?: ChatContext;
  reference_date?: string;
  request_id?: string;
  retry_after?: number;
  sources?: Source[];
  execution?: Execution;
  cache?: { status: string; original?: { request_id?: string; execution?: Execution } };
} & (
  | ({ outcome: 'answer' } & Answer)
  | { outcome: 'clarification' | 'insufficient_evidence' | 'rejected' | 'failure'; workflow?: string | null }
);
type Update = { type: 'progress'; stage: string } | { type: 'delta'; text: string };
const terminalOutcomes = ['answer', 'clarification', 'insufficient_evidence', 'rejected', 'failure'];

export class ChatRequestError extends Error {}

function validCitations(value: string[]): boolean {
  return Array.isArray(value) && value.every(id => typeof id === 'string');
}

function validClaims(value: Claim[]): boolean {
  return Array.isArray(value) && value.every(claim =>
    typeof claim?.text === 'string' && validCitations(claim.citations));
}

function validAnswer(result: Answer): boolean {
  switch (result.workflow) {
    case 'summary': {
      const { summary } = result;
      return !!summary && validClaims(summary.facts) && validClaims(summary.concerns)
        && Array.isArray(summary.actions) && summary.actions.every(action => typeof action?.task === 'string'
          && [action.owner, action.due_date].every(value => value === null || typeof value === 'string')
          && (action.completion === null || typeof action.completion === 'boolean')
          && validCitations(action.citations));
    }
    case 'rag':
      return !!result.answer && validClaims(result.answer.claims)
        && (result.answer.missing_evidence === null || typeof result.answer.missing_evidence === 'string');
    case 'sql':
      return typeof result.sql === 'string' && typeof result.row_meaning === 'string'
        && Array.isArray(result.columns) && result.columns.every(column => typeof column?.name === 'string')
        && Array.isArray(result.rows) && result.rows.every(row => Array.isArray(row)
          && row.length === result.columns.length && row.every(cell => cell === null || typeof cell === 'string'
            || typeof cell === 'boolean' || (typeof cell === 'number' && Number.isFinite(cell))))
        && typeof result.truncated === 'boolean';
    default:
      return false;
  }
}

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
          if (!result || !terminalOutcomes.includes(result.outcome)
            || (result.outcome === 'failure') !== (event.type === 'error')
            || [result.reason, result.clarification, result.workflow, result.reference_date, result.request_id]
              .some(value => value != null && typeof value !== 'string')
            || (result.context != null && (typeof result.context !== 'object' || Array.isArray(result.context)))
            || (result.outcome === 'answer' && !validAnswer(result))) {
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
