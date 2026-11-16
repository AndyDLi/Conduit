'use client';

import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { TurnResult } from './chat-result';
import { ChatRequestError, readChatStream } from './chat-stream';
import type { ChatContext, ChatResult } from './chat-stream';

const api = process.env.NEXT_PUBLIC_CONDUIT_API_URL?.replace(/\/$/, '');
const snapshot = '2026-10-20';
const pageSize = 50;

type Account = { account_id: string; name: string };
type Document = { document_id: string; title: string; source_date: string };
type Page<T> = { items: T[]; next_offset: number | null };
type Turn = { question: string; result?: ChatResult; error?: string; wait?: number };

function useLookup<T>(url: string | null) {
  const [loaded, setLoaded] = useState<{ url: string; page?: Page<T>; error?: string }>();
  useEffect(() => {
    if (!url) return;
    const controller = new AbortController();
    fetch(url, { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error('Lookup failed.');
      const page: Page<T> = await response.json();
      if (!controller.signal.aborted) setLoaded({ url, page });
    }).catch(() => {
      if (!controller.signal.aborted) setLoaded({ url, error: 'Lookup failed. Change the selection to retry.' });
    });
    return () => controller.abort();
  }, [url]);
  return loaded?.url === url ? loaded : undefined;
}

export default function ChatPage() {
  const [session, setSession] = useState(0);
  return <Chat key={session} reset={() => setSession(current => current + 1)} />;
}

function Chat({ reset }: { reset: () => void }) {
  const [{ search, offset }, setFilter] = useState({ search: '', offset: 0 });
  const [account, setAccount] = useState<Account | null>(null);
  const [documentId, setDocumentId] = useState('');
  const [date, setDate] = useState(snapshot);
  const [draft, setDraft] = useState('');
  const [context, setContext] = useState<ChatContext | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [active, setActive] = useState<{ stage: string; preview: string } | null>(null);
  const sending = useRef(false);

  const query = new URLSearchParams({ q: search, limit: String(pageSize), offset: String(offset) });
  const accounts = useLookup<Account>(api ? `${api}/accounts?${query}` : null);
  const accountId = account?.account_id ?? '';
  const documentUrl = api && accountId && date
    ? `${api}/accounts/${encodeURIComponent(accountId)}/documents?reference_date=${date}` : null;
  const documents = useLookup<Document>(documentUrl);
  const options = accounts?.page?.items ?? [];
  const accountOptions = account && !options.some(item => item.account_id === accountId)
    ? [account, ...options] : options;
  const nextOffset = accounts?.page?.next_offset;

  function clearDocument() {
    setDocumentId('');
    setContext(previous => previous?.document_id
      ? { ...previous, document_id: null, previous_question: null } : previous);
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const question = draft.trim();
    if (!api || !date || !question || sending.current) return;
    const started = performance.now();
    sending.current = true;
    setActive({ stage: '', preview: '' });
    const controller = new AbortController();
    try {
      const response = await fetch(`${api}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, account_id: accountId || null, document_id: documentId || null,
          reference_date: date, context }),
        signal: controller.signal,
      });
      const result = await readChatStream(response, update => {
        setActive(current => current && (update.type === 'progress'
          ? { ...current, stage: update.stage.replaceAll('_', ' ') }
          : { ...current, preview: current.preview + update.text }));
      });
      const wait = (performance.now() - started) / 1000;
      if (result.context) setContext(result.context);
      setTurns(previous => [...previous, { question, result, wait }]);
      setDraft('');
    } catch (error) {
      const message = error instanceof ChatRequestError ? error.message : 'Request interrupted. Try again.';
      setTurns(previous => [...previous, { question, error: message }]);
    } finally {
      controller.abort();
      sending.current = false;
      setActive(null);
    }
  }

  return (
    <main>
      <h1>Conduit</h1>
      <p>Synthetic customer data</p>
      {!api && <p role="alert">Set NEXT_PUBLIC_CONDUIT_API_URL to connect to FastAPI.</p>}
      <button type="button" onClick={reset} disabled={!!active}>New chat</button>
      <fieldset disabled={!!active || !api}>
        <legend>Scope</legend>
        <label>Search accounts
          <input maxLength={64} value={search}
            onChange={event => setFilter({ search: event.target.value, offset: 0 })} />
        </label>
        <label htmlFor="account">Account</label>
        <select id="account" value={accountId} onChange={event => {
          const selected = options.find(item => item.account_id === event.target.value);
          setAccount(selected ?? null);
          clearDocument();
          if (!selected) setContext(null);
        }}>
          <option value="">Any account</option>
          {accountOptions.map(item => <option key={item.account_id} value={item.account_id}>
            {item.name} ({item.account_id})
          </option>)}
        </select>
        <div role="status">{accounts?.error ?? (!accounts ? 'Loading accounts…'
          : !options.length ? 'No matching accounts.' : '')}</div>
        <div>
          <button disabled={!offset} onClick={() => setFilter({ search, offset: Math.max(0, offset - pageSize) })}>
            Previous accounts
          </button>{' '}
          <button disabled={nextOffset == null} onClick={() => setFilter({ search, offset: nextOffset ?? 0 })}>
            Next accounts
          </button>
        </div>
        <label>Reference date
          <input type="date" value={date} onChange={event => { setDate(event.target.value); clearDocument(); }} />
        </label>
        <label htmlFor="document">Document</label>
        <select id="document" disabled={!documents?.page?.items.length} value={documentId} onChange={event => {
          if (event.target.value) setDocumentId(event.target.value);
          else clearDocument();
        }}>
          <option value="">Any document</option>
          {documents?.page?.items.map(item => <option key={item.document_id} value={item.document_id}>
            {item.title} ({item.source_date})
          </option>)}
        </select>
        {documentUrl && <div role="status">{documents?.error ?? (!documents ? 'Loading documents…'
          : !documents.page?.items.length ? 'No documents at this date.' : '')}</div>}
      </fieldset>
      {turns.map(({ question, result, error, wait }, index) => (
        <article key={index}>
          <p><strong>{question}</strong></p>
          {error && <p role="alert">{error}</p>}
          {result && api && <TurnResult result={result} api={api} wait={wait} />}
        </article>
      ))}
      {active && <article>
        <p role="status">{active.stage ? `Completed ${active.stage}. Waiting…` : 'Waiting for Conduit…'}</p>
        {active.preview && <><p>Provisional output</p><pre>{active.preview}</pre></>}
      </article>}
      <form onSubmit={submit}>
        <label>Question
          <input maxLength={2000} required disabled={!!active} value={draft}
            onChange={event => setDraft(event.target.value)} />
        </label>
        <button disabled={!!active || !draft.trim() || !date || !api}>Send</button>
      </form>
    </main>
  );
}
