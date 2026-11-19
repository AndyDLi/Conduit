import assert from 'node:assert/strict';
import { test } from 'node:test';

import { citationEntries, loadPassage, passageUrl } from '../app/citations.ts';
import type { Source } from '../app/chat-stream.ts';

const reference = {
  citation_id: 'a/b:p2', account_id: 'account 1', title: 'Review', source_date: '2026-10-14',
} satisfies Source;

test('citation order follows the answer and retains unavailable references', () => {
  const entries = citationEntries(['unknown:p1', reference.citation_id, 'unknown:p1'], [reference]);
  assert.deepEqual(entries, [
    { id: 'unknown:p1', number: 1, source: undefined },
    { id: reference.citation_id, number: 2, source: reference },
  ]);
});

test('passage URL uses the cited account, citation and reference date', () => {
  assert.equal(passageUrl('/api', '2026-10-20', reference),
    '/api/accounts/account%201/sources/a%2Fb%3Ap2?reference_date=2026-10-20');
  assert.equal(passageUrl('/api', undefined, reference), undefined);
  assert.equal(passageUrl('/api', '2026-10-20', undefined), undefined);
});

test('only the requested passage is accepted and lookup errors are surfaced', async () => {
  const signal = new AbortController().signal;
  const mock = async (_url: unknown, init?: RequestInit) => {
    assert.equal(init?.signal, signal);
    return Response.json({ ...reference, text: '<b>Original text</b>' });
  };
  assert.equal(await loadPassage('/source', reference, signal, mock), '<b>Original text</b>');
  assert.equal(await loadPassage('/source', reference, signal, async () => new Response(null, { status: 404 })),
    undefined);
  await assert.rejects(loadPassage('/source', reference, signal, async () =>
    Response.json({ ...reference, account_id: 'other', text: 'Wrong passage' })));
  await assert.rejects(loadPassage('/source', reference, signal, async () => new Response(null, { status: 500 })));
});

test('a delayed response cannot supply a passage after its lookup was canceled', async () => {
  const controller = new AbortController();
  const response = Promise.withResolvers<Response>();
  const pending = loadPassage('/source', reference, controller.signal, () => response.promise);
  controller.abort();
  response.resolve(Response.json({ ...reference, text: 'Late passage' }));
  await assert.rejects(pending, { name: 'AbortError' });
});
