"""Reject incomplete, oversized, or altered synthetic sources."""

from .generate import MAX_CHARACTERS, generate_corpus


def validate_corpus(records, relational_records, seed=42):
    # This corpus has fixed templates, so exact regeneration also checks narrative facts.
    if records != generate_corpus(relational_records, seed):
        raise ValueError('Corpus differs from the source records or has invalid document or passage fields.')
    paragraphs = {}
    for passage in records['document_passages']:
        paragraphs.setdefault(passage['document_id'], []).append(passage['text'])
    if any(len('\n\n'.join(parts)) > MAX_CHARACTERS for parts in paragraphs.values()):
        raise ValueError(f'A document exceeds the {MAX_CHARACTERS}-character limit. Nothing was truncated.')
