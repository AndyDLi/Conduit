import type { ChatResult, Execution, Source } from './chat-stream';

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

function availableSources(sources?: Source[]): Map<string, Source> {
  return new Map(Array.isArray(sources) ? sources
    .filter(source => typeof source?.citation_id === 'string' && typeof source.account_id === 'string'
      && typeof source.title === 'string' && typeof source.source_date === 'string')
    .map(source => [source.citation_id, source]) : []);
}

function passageLink(api: string, date: unknown, id: string, source?: Source) {
  if (!source?.account_id || typeof date !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(date)) {
    return <span>{id} (source unavailable)</span>;
  }
  const query = new URLSearchParams({ reference_date: date });
  const href = `${api}/accounts/${encodeURIComponent(source.account_id)}/sources/${encodeURIComponent(id)}?${query}`;
  return <a href={href} target="_blank" rel="noreferrer">{source.title} · {source.source_date} · {id}</a>;
}

function Passages({ sources, api, cutoff }: { sources: Map<string, Source>; api: string; cutoff: unknown }) {
  return sources.size ? <ul>{[...sources].map(([id, source]) => <li key={id}>
    {passageLink(api, cutoff, id, source)}
  </li>)}</ul> : <p>No source references available.</p>;
}

function Metrics({ execution, requestId, api }: { execution?: Execution; requestId?: string; api: string }) {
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
      <Passages sources={availableSources(retrieval.sources)} api={api} cutoff={retrieval.reference_date} />
    </>}
    {embedding && <p>Query embedding calls {count(embedding.attempts)} · Duration {duration(embedding.seconds)}
      {' · '}Input tokens {count(embedding.input_tokens)}</p>}
  </>;
}

export function TurnResult({ result, api, wait }: { result: ChatResult; api: string; wait?: number }) {
  const cited = availableSources(result.sources);
  const citations = (ids: string[]) => <ul>
    {ids.map((id, index) => <li key={index}>{passageLink(api, result.reference_date, id, cited.get(id))}</li>)}
  </ul>;
  const statements = (items: { text: string; citations: string[] }[]) => <ul>
    {items.map((item, index) => <li key={index}>{item.text}{citations(item.citations)}</li>)}
  </ul>;
  const retrieval = result.execution?.retrieval;
  const referenceDate = result.reference_date ?? retrieval?.reference_date ?? result.context?.reference_date;
  const cache = result.cache;
  const cacheStatus = typeof cache?.status === 'string' ? cache.status.replaceAll('_', ' ') : 'inactive';
  const original = cache?.status === 'hit' ? cache.original : undefined;
  const showCitedSources = result.workflow === 'summary'
    || (result.workflow === 'rag' && !retrieval && !original?.execution?.retrieval);
  const workflow = result.workflow === 'rag' ? 'Cited RAG' : result.workflow === 'sql' ? 'SQL'
    : result.workflow === 'summary' ? 'Summary' : result.workflow === null ? 'No workflow selected' : 'Unknown';

  return <>
    {result.outcome !== 'answer' && <p>
      <strong>{outcomes[result.outcome]}.</strong>{' '}
      {result.clarification ?? result.reason?.replaceAll('_', ' ')}
      {knownNumber(result.retry_after) && <> Retry after {result.retry_after} s.</>}
    </p>}
    {result.outcome === 'answer' && result.workflow === 'summary' && <>
      <h3>Facts</h3>{statements(result.summary.facts)}
      {result.summary.concerns.length > 0 && <><h3>Concerns</h3>{statements(result.summary.concerns)}</>}
      {result.summary.actions.length > 0 && <><h3>Actions</h3><ul>
        {result.summary.actions.map((action, index) => <li key={index}>
          {action.task}
          <div>Owner {action.owner ?? 'Unknown'} · Due {action.due_date ?? 'Unknown'}
            {' · '}Completion {action.completion === null ? 'Unknown' : action.completion ? 'Yes' : 'No'}</div>
          {citations(action.citations)}
        </li>)}
      </ul></>}
    </>}
    {result.outcome === 'answer' && result.workflow === 'rag' && <>
      {statements(result.answer.claims)}
      {result.answer.missing_evidence && <p><strong>Evidence gap.</strong> {result.answer.missing_evidence}</p>}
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
    <details>
      <summary>Execution details</summary>
      <p>Workflow · {workflow}</p>
      {typeof referenceDate === 'string' && <p>Reference date · {referenceDate}</p>}
      {result.outcome === 'answer' && result.workflow === 'sql' && <><h3>Executed SQL</h3><pre>{result.sql}</pre></>}
      {showCitedSources && <>
        <h3>Cited sources</h3>
        <Passages sources={cited} api={api} cutoff={result.reference_date} />
      </>}
      <p>Response cache {cacheStatus}</p>
      {knownNumber(wait) && <p>Browser wait {duration(wait)}</p>}
      <section aria-label="Current request">
        <h3>Current request</h3>
        <Metrics execution={result.execution} requestId={result.request_id} api={api} />
      </section>
      {original && <section aria-label="Original cached run">
        <h3>Original cached run</h3>
        <Metrics execution={original.execution} requestId={original.request_id} api={api} />
      </section>}
    </details>
  </>;
}
