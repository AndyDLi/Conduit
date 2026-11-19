import assert from 'node:assert/strict';
import { test } from 'node:test';

import { readChatStream } from '../app/chat-stream.ts';

function response(...chunks: Uint8Array[]) {
  return new Response(new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      controller.close();
    },
  }), { headers: { 'Content-Type': 'application/x-ndjson' } });
}

const bytes = (text: string) => new TextEncoder().encode(text);

test('decodes split UTF-8 and NDJSON and returns the final result intact', async () => {
  const delta = bytes('{"type":"delta","text":"café"}\n');
  const result = {
    workflow: 'sql', outcome: 'answer', context: { account_id: 'A000001' },
    sql: 'SELECT annual_value_usd, renewal_date FROM public.contracts', row_meaning: 'One row per contract.',
    columns: [{ name: 'amount', type_oid: 1700 }, { name: 'renewal_date', type_oid: 1082 }],
    rows: [['123.45', null]], truncated: false,
  };
  const updates: object[] = [];
  const terminal = await readChatStream(response(
    bytes('{"type":"progress","stage":"load_document"}\n'),
    delta.slice(0, 1),
    delta.slice(1, delta.indexOf(195) + 1),
    delta.slice(delta.indexOf(195) + 1),
    bytes(JSON.stringify({ type: 'final', result }) + '\n'),
  ), event => updates.push(event));

  assert.deepEqual(updates, [
    { type: 'progress', stage: 'load_document' },
    { type: 'delta', text: 'café' },
  ]);
  assert.deepEqual(terminal, result);
});

test('returns a terminal error with its reason and available context', async () => {
  const result = { outcome: 'failure', reason: 'generation_timeout', context: { account_id: 'A000001' } };
  const terminal = await readChatStream(response(
    bytes(JSON.stringify({ type: 'error', result }) + '\n'),
  ), () => assert.fail('Unexpected update'));
  assert.deepEqual(terminal, result);
});

test('rejects interrupted and malformed streams', async () => {
  for (const text of [
    '{"type":"delta","text":"partial"}\n',
    '{"type":"final","result":{}}\n',
    '{"type":"final","result":{"outcome":"clarification","reason":42}}\n',
    '{"type":"final","result":{"outcome":"clarification","context":17}}\n',
    '{"type":"final","result":{"outcome":"answer"}',
    'invalid JSON\n',
  ]) {
    await assert.rejects(readChatStream(response(bytes(text)), () => {}));
  }
});

test('rejects answer payloads with invalid display fields', async () => {
  for (const fields of [
    { workflow: 'summary', summary: { facts: [null], concerns: [], actions: [] } },
    { workflow: 'rag', answer: { claims: [{ text: 'A claim', citations: [null] }], missing_evidence: null } },
    { workflow: 'sql', sql: 'SELECT 1', row_meaning: 'One row.', columns: [{ name: 'one' }],
      rows: [[1, 2]], truncated: false },
    { workflow: 'unexpected' },
  ]) {
    const event = { type: 'final', result: { outcome: 'answer', ...fields } };
    await assert.rejects(readChatStream(response(bytes(JSON.stringify(event) + '\n')), () => {}),
      /Invalid terminal chat event/);
  }
});
