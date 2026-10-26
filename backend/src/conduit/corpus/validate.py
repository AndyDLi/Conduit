"""Check stored source relationships, passage order, dates, and document size."""

from datetime import date

from conduit.seed.generate import REFERENCE_DATE
from .generate import MAX_CHARACTERS


def validate_corpus(records, relational_records):
    accounts = {row['account_id'] for row in relational_records['accounts']}
    documents = {row['document_id']: row for row in records['documents']}
    if len(documents) != len(records['documents']):
        raise ValueError('Duplicate document IDs.')
    paragraphs = {key: [] for key in documents}
    for document in documents.values():
        if document['account_id'] not in accounts or date.fromisoformat(document['source_date']) > REFERENCE_DATE:
            raise ValueError('Invalid document account or source date.')
    for passage in records['document_passages']:
        key = passage['document_id']
        if key not in documents or not isinstance(passage['text'], str) or not passage['text'].strip():
            raise ValueError('Invalid passage document or text.')
        parts = paragraphs[key]
        if type(passage['passage_number']) is not int or passage['passage_number'] != len(parts) + 1:
            raise ValueError('Passage numbers must be consecutive and start at one.')
        parts.append(passage['text'])
    for parts in paragraphs.values():
        if not parts:
            raise ValueError('A document needs source passages.')
        if len('\n\n'.join(parts)) > MAX_CHARACTERS:
            raise ValueError(f'A document exceeds the {MAX_CHARACTERS}-character limit. Nothing was truncated.')
