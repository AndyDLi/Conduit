import { useEffect, useRef, useState } from 'react';
import { loadPassage, passageUrl } from './citations';
import type { CitationEntry } from './citations';
import type { Source } from './chat-stream';

export type SourceSelection = {
  entries: CitationEntry[];
  date?: string;
  selected?: string;
  heading?: string;
  trigger: HTMLButtonElement;
};

function Passage({ url, source }: { url: string; source: Source }) {
  const [request, setRequest] = useState(0);
  const [result, setResult] = useState<{ request: number; text?: string; failed?: boolean }>();
  useEffect(() => {
    const controller = new AbortController();
    loadPassage(url, source, controller.signal).then(text => {
      if (!controller.signal.aborted) setResult({ request, text });
    }).catch(() => {
      if (!controller.signal.aborted) setResult({ request, failed: true });
    });
    return () => controller.abort();
  }, [request, source, url]);

  if (result?.request !== request) return <p role="status">Loading passage…</p>;
  if (result.failed) return <div>
    <p role="alert">Could not load this passage.</p>
    <button type="button" onClick={event => {
      event.currentTarget.closest('li')?.querySelector('button')?.focus();
      setRequest(previous => previous + 1);
    }}>Retry passage</button>
  </div>;
  return result.text === undefined ? <p role="status">Passage unavailable.</p> : <p>{result.text}</p>;
}

export function SourcesPanel({ api, selection, close }: {
  api: string; selection: SourceSelection; close: () => void;
}) {
  const [expanded, setExpanded] = useState(selection.selected);
  const panel = useRef<HTMLElement>(null);
  useEffect(() => {
    const target = panel.current?.querySelector<HTMLElement>('button[aria-expanded="true"]')
      ?? panel.current?.querySelector('h2');
    target?.focus();
  }, []);

  return <aside className="sources-panel" id="sources-panel" aria-labelledby="sources-heading" ref={panel}
    onKeyDown={event => {
      if (event.key === 'Escape') close();
    }}>
    <div className="sources-title">
      <h2 id="sources-heading" tabIndex={-1}>{selection.heading ?? 'Sources'}</h2>
      <button aria-label="Close sources" type="button" onClick={close}>×</button>
    </div>
    <ol className="source-list">
      {selection.entries.map(({ id, number, source }) => {
        const open = expanded === id;
        const contentId = `source-passage-${number}`;
        const url = passageUrl(api, selection.date, source);
        return <li key={id}>
          <button className="source-toggle" aria-expanded={open} aria-controls={contentId} type="button"
            onClick={() => setExpanded(open ? undefined : id)}>
            <span className="source-number">{number}</span>
            <span className="source-title">
              {source?.title ?? 'Source unavailable'}
              <small>{source ? `${source.source_date} · Passage ${id.split(':p').at(-1)}` : id}</small>
            </span>
            <span className="chevron" aria-hidden="true" />
          </button>
          <div className="passage-text" id={contentId} hidden={!open}>
            {open && (url && source ? <Passage url={url} source={source} /> : <p>Passage unavailable.</p>)}
          </div>
        </li>;
      })}
    </ol>
  </aside>;
}
