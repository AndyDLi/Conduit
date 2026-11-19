'use client';

import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { TurnResult } from './chat-result';
import { ChatRequestError, readChatStream } from './chat-stream';
import type { ChatContext, ChatResult } from './chat-stream';
import { advanceWorkflow, workflowLabels, workflowStatus } from './workflow-progress';
import type { WorkflowPhase } from './workflow-progress';
import { SourcesPanel } from './sources-panel';
import type { SourceSelection } from './sources-panel';

const api = process.env.NEXT_PUBLIC_CONDUIT_API_URL?.trim().replace(/\/$/, '') || 'http://127.0.0.1:8000';
const snapshot = '2026-10-20';
const pageSize = 50;

type Account = { account_id: string; name: string };
type Document = { document_id: string; title: string; source_date: string };
type Page<T> = { items: T[]; next_offset: number | null };
type Turn = { question: string; phase: WorkflowPhase; result?: ChatResult; error?: string; wait?: number };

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
  const [active, setActive] = useState<{ phase: WorkflowPhase; preview: string } | null>(null);
  const [sources, setSources] = useState<{ selection: SourceSelection; turn: number; revision: number }>();
  const sending = useRef(false);
  const transcript = useRef<HTMLDivElement>(null);
  const sourceRevision = useRef(0);
  const lastTurn = turns.at(-1);
  const hasAnswer = turns.some(turn => turn.result?.outcome === 'answer');
  const steps = active ? workflowStatus(active.phase)
    : workflowStatus(lastTurn?.phase, lastTurn?.result ?? (lastTurn?.error ? 'interrupted' : undefined));

  const query = new URLSearchParams({ q: search, limit: String(pageSize), offset: String(offset) });
  const accounts = useLookup<Account>(`${api}/accounts?${query}`);
  const accountId = account?.account_id ?? '';
  const documentUrl = accountId && date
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

  function viewExecution() {
    const details = [...transcript.current?.querySelectorAll<HTMLDetailsElement>('[data-execution]') ?? []].at(-1);
    if (!details) return;
    details.open = true;
    details.querySelector('summary')?.focus();
  }

  function closeSources() {
    const trigger = sources?.selection.trigger;
    const details = trigger?.closest('details:not([open])');
    (details ? details.querySelector('summary') : trigger)?.focus();
    setSources(undefined);
  }

  function openSources(selection: SourceSelection, turn: number) {
    if (!selection.selected && sources?.turn === turn && !sources.selection.heading) {
      selection.trigger.focus();
      setSources(undefined);
      return;
    }
    setSources({ selection, turn, revision: ++sourceRevision.current });
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const question = draft.trim();
    if (!date || !question || sending.current) return;
    const started = performance.now();
    let phase: WorkflowPhase = 0;
    sending.current = true;
    setActive({ phase, preview: '' });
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
        phase = advanceWorkflow(phase, update.type === 'progress' ? update.stage : 'preview');
        const completedPhase = phase;
        setActive(current => current && ({
          phase: completedPhase,
          preview: update.type === 'delta' ? current.preview + update.text : current.preview,
        }));
      });
      const wait = (performance.now() - started) / 1000;
      if (result.context) setContext(result.context);
      setTurns(previous => [...previous, { question, phase, result, wait }]);
      setDraft('');
    } catch (error) {
      const message = error instanceof ChatRequestError ? error.message : 'Request interrupted. Try again.';
      setTurns(previous => [...previous, { question, phase, error: message }]);
    } finally {
      controller.abort();
      sending.current = false;
      setActive(null);
    }
  }

  return (
    <main className="chat-page">
      <header className="titlebar">
        <h1><span className="wordmark-icon" aria-hidden="true" />Conduit</h1>
        <div className="titlebar-controls">
          <span>Synthetic data</span>
          <button type="button" onClick={reset} disabled={!!active}>New Chat</button>
        </div>
      </header>
      <fieldset className="scope" disabled={!!active}>
        <legend className="sr-only">Scope</legend>
        <details className="account-picker">
          <summary aria-disabled={!!active} onClick={event => { if (active) event.preventDefault(); }}>
            Account
            <span className="account-selection">
              <span>{account?.name ?? 'Any account'}</span>
            </span>
          </summary>
          <div className="account-controls">
            <label>Search accounts
              <input maxLength={64} value={search}
                onChange={event => setFilter({ search: event.target.value, offset: 0 })} />
            </label>
            <label>Select account
              <select value={accountId} onChange={event => {
                const selected = accountOptions.find(item => item.account_id === event.target.value);
                setAccount(selected ?? null);
                clearDocument();
                if (!selected) setContext(null);
                const picker = event.currentTarget.closest('details');
                if (picker) {
                  picker.open = false;
                  picker.querySelector('summary')?.focus();
                }
              }}>
                <option value="">Any account</option>
                {accountOptions.map(item => <option key={item.account_id} value={item.account_id}>
                  {item.name} ({item.account_id})
                </option>)}
              </select>
            </label>
            <div className="account-pages">
              <button type="button" disabled={!offset}
                onClick={() => setFilter({ search, offset: Math.max(0, offset - pageSize) })}>
                Previous accounts
              </button>
              <button type="button" disabled={nextOffset == null}
                onClick={() => setFilter({ search, offset: nextOffset ?? 0 })}>
                Next accounts
              </button>
            </div>
            <div className="lookup-status" role="status">
              {accounts?.error ?? (!accounts ? 'Loading accounts…' : !options.length ? 'No matching accounts.' : '')}
            </div>
          </div>
        </details>
        <label>Reference date
          <input type="date" value={date} onChange={event => { setDate(event.target.value); clearDocument(); }} />
        </label>
        <label>Document
          <select className="document-select" disabled={!documents?.page?.items.length}
            value={documentId} onChange={event => {
              if (event.target.value) setDocumentId(event.target.value);
              else clearDocument();
            }}>
            <option value="">Any Document</option>
            {documents?.page?.items.map(item => <option key={item.document_id} value={item.document_id}>
              {item.title} ({item.source_date})
            </option>)}
          </select>
        </label>
        {documentUrl && <div className="lookup-status" role="status">
          {documents?.error ?? (!documents ? 'Loading documents…'
            : !documents.page?.items.length ? 'No documents at this date.' : '')}
        </div>}
      </fieldset>
      <section className="workflow-strip" aria-labelledby="workflow-label">
        <h2 id="workflow-label">Workflow status</h2>
        <ol aria-hidden="true">
          {steps.map((status, index) => (
            <li key={workflowLabels[index]} data-status={status}>
              {index > 0 && <span className="workflow-dots"><i /><i /><i /></span>}
              <span className="workflow-step">
                <span className="step-mark">{status === 'complete' ? '✓' : ''}</span>
                {workflowLabels[index]}
                {(status === 'skipped' || status === 'stopped') && <small>{status}</small>}
              </span>
            </li>
          ))}
        </ol>
        <button className="view-execution" type="button" onClick={viewExecution}
          disabled={!!active || !lastTurn?.result}>View Execution</button>
        <p className="sr-only" role="status">
          {steps.map((status, index) => `${workflowLabels[index]} ${status}`).join('. ')}.
        </p>
      </section>
      <div className="workspace" data-with-sources={!!sources}>
        <section className="conversation" aria-label="Conversation">
          <div className="transcript" ref={transcript}>
            {turns.map(({ question, result, error, wait }, index) => (
              <article className="turn" key={index}>
                <h2 className="turn-question">{question}</h2>
                {error && <p role="alert">{error}</p>}
                {result && <TurnResult result={result} wait={wait}
                  sourcesOpen={sources?.turn === index && !sources.selection.heading}
                  openSources={selection => openSources(selection, index)} />}
              </article>
            ))}
            {active?.preview && <article className="turn">
              <p>Provisional output</p><pre>{active.preview}</pre>
            </article>}
          </div>
          <form className="composer" onSubmit={submit}>
            <input aria-label="Question" maxLength={2000} required disabled={!!active} value={draft}
              placeholder={hasAnswer ? 'Ask for a Follow Up' : 'Ask a Question'}
              onChange={event => setDraft(event.target.value)} />
            <button aria-label="Send" disabled={!!active || !draft.trim() || !date}>
              <span aria-hidden="true">↑</span>
            </button>
          </form>
        </section>
        {sources && <SourcesPanel
          key={sources.revision} api={api} selection={sources.selection} close={closeSources} />}
      </div>
    </main>
  );
}
