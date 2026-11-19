import type { ReactNode } from 'react';
import { availableSources, citationEntries } from './citations';
import type { ChatResult, Execution, Source } from './chat-stream';
import type { SourceSelection } from './sources-panel';

type OpenSources = (selection: SourceSelection) => void;

const outcomes = {
  clarification: 'Clarification needed',
  insufficient_evidence: 'Insufficient evidence',
  rejected: 'Request rejected',
  failure: 'Request failed',
};

const knownNumber = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value) && value >= 0;
const count = (value: unknown) => knownNumber(value) ? String(value) : 'Unknown';
const duration = (value: unknown) => knownNumber(value) ? `${value.toFixed(3)} s` : 'Unknown';

function RetrievedSources({ sources, date, openSources }: {
  sources?: Source[]; date?: string; openSources: OpenSources;
}) {
  const entries = citationEntries([...availableSources(sources).keys()], sources);
  if (!entries.length) return <p>No source references available.</p>;
  return <ul>{entries.map(({ id, source }) => <li key={id}>
    <button type="button" onClick={event => openSources({
      entries, selected: id, date, heading: 'Retrieved sources', trigger: event.currentTarget,
    })}>{source?.title} · {source?.source_date} · {id}</button>
  </li>)}</ul>;
}

function Metrics({ execution, requestId, openSources }: {
  execution?: Execution; requestId?: string; openSources: OpenSources;
}) {
  const attempts = execution?.generation_attempts;
  const recorded = Array.isArray(attempts) && attempts.every(attempt => typeof attempt?.attempt_id === 'string')
    ? [...new Map(attempts.map(attempt => [attempt.attempt_id, attempt])).values()] : undefined;
  const embedding = execution?.embedding;
  const retrieval = execution?.retrieval;
  return <>
    {typeof requestId === 'string' && <p>Request ID {requestId}</p>}
    <p>Workflow duration {duration(execution?.request_seconds)}</p>
    <p>Generation calls {count(recorded?.length)}</p>
    {recorded && recorded.length > 0 && <ul>
      {recorded.map(({ attempt_id, model_seconds, usage_metadata }, index) => <li key={attempt_id}>
        Call {index + 1} ({attempt_id}) · {duration(model_seconds)}
        {' · '}Input tokens {count(usage_metadata?.input_tokens)}
        {' · '}Output tokens {count(usage_metadata?.output_tokens)}
        {' · '}Total tokens {count(usage_metadata?.total_tokens)}
      </li>)}
    </ul>}
    {retrieval && <>
      <p>Retrieval duration {duration(retrieval.seconds)}</p>
      <h4>Retrieved sources</h4>
      <RetrievedSources sources={retrieval.sources} date={retrieval.reference_date} openSources={openSources} />
    </>}
    {embedding && <p>Query embedding calls {count(embedding.attempts)} · Duration {duration(embedding.seconds)}
      {' · '}Input tokens {count(embedding.input_tokens)}</p>}
  </>;
}

export function TurnResult({ result, wait, openSources, sourcesOpen }: {
  result: ChatResult; wait?: number; openSources: OpenSources; sourcesOpen: boolean;
}) {
  const narrative = result.outcome === 'answer' && result.workflow !== 'sql' ? result : undefined;
  const items = narrative?.workflow === 'summary'
    ? [...narrative.summary.facts, ...narrative.summary.concerns, ...narrative.summary.actions]
    : narrative?.answer.claims ?? [];
  const entries = citationEntries(items.flatMap(item => item.citations), result.sources);
  const byId = new Map(entries.map(entry => [entry.id, entry]));
  const date = result.reference_date;
  const sourceCount = entries.length > 0 && <>
    {' '}<button className="source-count" type="button" aria-expanded={sourcesOpen}
      aria-controls={sourcesOpen ? 'sources-panel' : undefined}
      onClick={event => openSources({ entries, date, trigger: event.currentTarget })}>
      {entries.length} {entries.length === 1 ? 'source' : 'sources'}
    </button>
  </>;
  const citations = (ids: string[]) => [...new Set(ids)].map(id => {
    const entry = byId.get(id);
    return entry && <button className="citation" type="button" key={id}
      aria-label={`Read source ${entry.number}${entry.source ? `, ${entry.source.title}` : ''}`}
      onClick={event => openSources({ entries, selected: id, date, trigger: event.currentTarget })}>
      [{entry.number}]
    </button>;
  });
  const statements = (claims: { text: string; citations: string[] }[], end?: ReactNode) =>
    claims.map((claim, index) => <p className="answer-paragraph" key={index}>
      {claim.text}{citations(claim.citations)}{index === claims.length - 1 && end}
    </p>);
  const retrieval = result.execution?.retrieval;
  const referenceDate = result.reference_date ?? retrieval?.reference_date ?? result.context?.reference_date;
  const cache = result.cache;
  const cacheStatus = typeof cache?.status === 'string' ? cache.status.replaceAll('_', ' ') : 'inactive';
  const original = cache?.status === 'hit' ? cache.original : undefined;
  const workflow = result.workflow === 'rag' ? 'Cited RAG' : result.workflow === 'sql' ? 'SQL'
    : result.workflow === 'summary' ? 'Summary' : result.workflow === null ? 'No workflow selected' : 'Unknown';

  return <>
    {result.outcome !== 'answer' && <p>
      <strong>{outcomes[result.outcome]}.</strong>{' '}
      {result.clarification ?? result.reason?.replaceAll('_', ' ')}
      {knownNumber(result.retry_after) && <> Retry after {result.retry_after} s.</>}
    </p>}
    {result.outcome === 'answer' && result.workflow === 'summary' && <>
      {statements(result.summary.facts,
        !result.summary.concerns.length && !result.summary.actions.length && sourceCount)}
      {result.summary.concerns.length > 0 && <>
        <h3>Concerns</h3>{statements(result.summary.concerns, !result.summary.actions.length && sourceCount)}
      </>}
      {result.summary.actions.length > 0 && <><h3>Actions</h3>
        {result.summary.actions.map((action, index) => <p className="answer-paragraph" key={index}>
          {action.task}{citations(action.citations)}
          <span className="action-meta">Owner {action.owner ?? 'Unknown'} · Due {action.due_date ?? 'Unknown'}
            {' · '}Completion {action.completion === null ? 'Unknown' : action.completion ? 'Yes' : 'No'}
            {index === result.summary.actions.length - 1 && sourceCount}
          </span>
        </p>)}
      </>}
    </>}
    {result.outcome === 'answer' && result.workflow === 'rag' && <>
      {statements(result.answer.claims, !result.answer.missing_evidence && sourceCount)}
      {result.answer.missing_evidence && <p className="answer-paragraph">
        <strong>Evidence gap.</strong> {result.answer.missing_evidence}{sourceCount}
      </p>}
    </>}
    {result.outcome === 'answer' && result.workflow === 'sql' && <>
      <p>{result.row_meaning}</p>
      {typeof result.scope_note === 'string' && <p>{result.scope_note}</p>}
      {result.truncated ? <p>Results truncated. Showing {result.rows.length === 1
        ? 'the first row' : `the first ${result.rows.length} rows`}.</p>
        : result.rows.length === 0 && <p>No rows returned.</p>}
      <div className="table-scroll" role="region" aria-label="SQL results" tabIndex={0}>
        <table>
          <thead><tr>{result.columns.map(({ name }, index) => <th scope="col" key={index}>{name}</th>)}</tr></thead>
          <tbody>{result.rows.map((row, index) => <tr key={index}>
            {row.map((cell, column) => <td key={column}>
              {cell === null ? <em>NULL</em> : cell === '' ? <em>Empty string</em> : String(cell)}
            </td>)}
          </tr>)}</tbody>
        </table>
      </div>
    </>}
    <details data-execution>
      <summary>Execution details</summary>
      <p>Workflow · {workflow}</p>
      {typeof referenceDate === 'string' && <p>Reference date · {referenceDate}</p>}
      {result.outcome === 'answer' && result.workflow === 'sql' && <><h3>Executed SQL</h3><pre>{result.sql}</pre></>}
      <p>Response cache {cacheStatus}</p>
      {knownNumber(wait) && <p>Browser wait {duration(wait)}</p>}
      <section aria-label="Current request">
        <h3>Current request</h3>
        <Metrics execution={result.execution} requestId={result.request_id} openSources={openSources} />
      </section>
      {original && <section aria-label="Original cached run">
        <h3>Original cached run</h3>
        <Metrics execution={original.execution} requestId={original.request_id} openSources={openSources} />
      </section>}
    </details>
  </>;
}
