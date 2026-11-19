import type { Source } from './chat-stream';

export type CitationEntry = { id: string; number: number; source?: Source };

export function availableSources(sources?: Source[]): Map<string, Source> {
  return new Map(Array.isArray(sources) ? sources
    .filter(source => typeof source?.citation_id === 'string' && typeof source.account_id === 'string'
      && typeof source.title === 'string' && typeof source.source_date === 'string')
    .map(source => [source.citation_id, source]) : []);
}

export function citationEntries(ids: string[], sources?: Source[]): CitationEntry[] {
  const byId = availableSources(sources);
  return [...new Set(ids)].map((id, index) => ({ id, number: index + 1, source: byId.get(id) }));
}

export function passageUrl(api: string, date: unknown, source?: Source): string | undefined {
  if (!source?.account_id || typeof date !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(date)) return;
  const account = encodeURIComponent(source.account_id);
  const citation = encodeURIComponent(source.citation_id);
  const query = new URLSearchParams({ reference_date: date });
  return `${api}/accounts/${account}/sources/${citation}?${query}`;
}

export async function loadPassage(url: string, source: Source, signal: AbortSignal, request = fetch) {
  const response = await request(url, { signal });
  signal.throwIfAborted();
  if (response.status === 404) return;
  if (!response.ok) throw new Error('Passage lookup failed.');
  const passage = await response.json();
  signal.throwIfAborted();
  if (passage?.citation_id !== source.citation_id || passage?.account_id !== source.account_id
    || typeof passage.text !== 'string') throw new Error('The source response did not match the passage.');
  return passage.text as string;
}
