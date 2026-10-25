"""Check authored reference answers without changing sources or approving human review."""

from datetime import date
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

import psycopg
from psycopg.pq import TransactionStatus

from conduit.corpus.generate import COLUMNS as CORPUS_COLUMNS, VERSIONS as CORPUS_VERSIONS
from conduit.db.connection import connect
from conduit.seed.artifacts import COLUMNS, encode, read_dataset
from conduit.seed.generate import REFERENCE_DATE, TIMEZONE
from conduit.seed.load import table_rows


def check_sql_reference(connection, reference, query):
    cursor = connection.execute(query, reference['params'])
    columns = [column.name for column in cursor.description]
    rows = [[str(value) if isinstance(value, (date, Decimal)) else value for value in row]
            for row in cursor.fetchall()]
    if columns != reference['columns'] or encode(rows) != encode(reference['rows']):
        raise ValueError(
            f"{reference['reference_id']}: SQL columns or exact typed rows differ from the expected answer."
        )


def validate_narrative(references, records):
    accounts = {row['account_id'] for row in records['accounts']}
    documents = {row['document_id']: row for row in records['documents']}
    passages = {f"{p['document_id']}:p{p['passage_number']}": p for p in records['document_passages']}
    for reference in references:
        identity = reference['reference_id']
        account = reference['account_id']
        cutoff = date.fromisoformat(reference['reference_date'])
        if account not in accounts or cutoff > REFERENCE_DATE:
            raise ValueError(f'{identity}: invalid account or reference date.')
        eligible = {key for key, doc in documents.items()
                    if doc['account_id'] == account and doc['source_date'] <= cutoff.isoformat()}
        scope = reference['document_ids']
        if scope is not None:
            if not scope or not set(scope) <= eligible:
                raise ValueError(f'{identity}: invalid document selection or source date.')
            eligible &= set(scope)
        outcome = reference['expected_outcome']
        items = reference['facts'] + reference['actions']
        for item in reference['facts']:
            if not isinstance(item.get('claim'), str) or not item['claim'].strip():
                raise ValueError(f'{identity}: a required fact has no claim.')
        for item in reference['actions']:
            fields = {'task', 'owner', 'due_date', 'completion', 'citations'}
            if not fields <= item.keys() or not isinstance(item['task'], str) or not item['task'].strip():
                raise ValueError(f'{identity}: an action is missing required fields.')
            if item['due_date'] is not None:
                date.fromisoformat(item['due_date'])
        if outcome == 'insufficient_evidence':
            if eligible or items or reference['untrusted_citations']:
                raise ValueError(f'{identity}: the claimed absence of evidence is incorrect.')
        elif outcome != 'answer' or not items:
            raise ValueError(f'{identity}: an answer needs supported facts or actions.')
        for item in items:
            if not item['citations']:
                raise ValueError(f'{identity}: a fact or action has no supporting citations.')
        citations = reference['untrusted_citations'] + [c for item in items for c in item['citations']]
        for citation in citations:
            passage = passages.get(citation)
            if passage is None or passage['document_id'] not in eligible:
                raise ValueError(f'{identity}: missing, wrong-account, out-of-scope, or future citation {citation}.')


def check_references(connection, reference_directory, data_directory):
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise RuntimeError('Reference checks require an idle connection.')
    directory, data = Path(reference_directory), Path(data_directory)
    names = ['sql.json', 'narrative.json', 'manifest.json']
    names += sorted(p.relative_to(directory).as_posix() for p in (directory / 'sql').glob('*.sql'))
    contents = {name: (directory / name).read_bytes() for name in names}
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()}
    digest = hashlib.sha256(encode(hashes)).hexdigest()
    sql_references = json.loads(contents['sql.json'])
    narrative = json.loads(contents['narrative.json'])
    identities = [r['reference_id'] for r in sql_references + narrative]
    if not identities or any(not isinstance(key, str) or not key.strip() for key in identities):
        raise ValueError('Reference IDs must be nonempty strings.')
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate reference IDs.')

    relational, source_manifest = read_dataset(data / 'relational')
    corpus, corpus_manifest = read_dataset(data / 'documents', columns=CORPUS_COLUMNS, versions=CORPUS_VERSIONS)
    expected_manifest = dict(
        CORPUS_VERSIONS,
        reference_version='references-v1',
        reference_date=REFERENCE_DATE.isoformat(),
        timezone=TIMEZONE,
        relational_dataset_id=hashlib.sha256(encode(source_manifest)).hexdigest(),
        corpus_id=hashlib.sha256(encode(corpus_manifest)).hexdigest(),
    )
    if json.loads(contents['manifest.json']) != expected_manifest:
        raise ValueError('Reference source identity, snapshot, or versions differ from the verified artifacts.')
    records = dict(relational, **corpus)
    validate_narrative(narrative, records)

    # Use one stable database snapshot for both source comparisons and reference queries.
    with connection.transaction():
        connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
        connection.execute("SET LOCAL statement_timeout = '2s'")
        connection.execute("SET LOCAL lock_timeout = '2s'")
        for name, fields in dict(COLUMNS, **CORPUS_COLUMNS).items():
            expected = sorted(tuple(row[field] for field in fields) for row in records[name])
            if table_rows(connection, name, fields) != expected:
                raise ValueError(f'Database source rows differ from artifacts for {name}.')
        for reference in sql_references:
            identity = reference['reference_id']
            name = reference['sql_file']
            if name not in contents or not name.startswith('sql/') or not name.endswith('.sql'):
                raise ValueError(f'{identity}: SQL file is outside the authored reference set.')
            params = reference['params']
            if params.get('reference_date', REFERENCE_DATE.isoformat()) != REFERENCE_DATE.isoformat():
                raise ValueError(f'{identity}: SQL reference date differs from the snapshot.')
            check_sql_reference(connection, reference, contents[name].decode('utf-8'))

    # Approval belongs to a person and applies only to the reviewed content digest.
    review = json.loads((directory / 'review.json').read_text(encoding='utf-8'))
    approved = (review['status'] == 'approved' and review['reference_digest'] == digest
                and bool(review.get('reviewer')) and bool(review.get('reviewed_on')))
    return {
        'mechanical_checks': 'passed',
        'sql_references': len(sql_references),
        'narrative_references': len(narrative),
        'reference_digest': digest,
        'human_review': 'approved' if approved else 'pending',
    }


def main():
    root = Path(__file__).resolve().parents[1]
    try:
        with connect() as connection:
            result = check_references(connection, root / 'eval/references', root / 'data/seeded')
        print(json.dumps(result, sort_keys=True))
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        print(f'Reference checks failed: {error}', file=sys.stderr)
        return 1
    except psycopg.Error as error:
        print(f'Reference query failed (SQLSTATE {error.sqlstate or "unavailable"}). Checks did not pass.',
              file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
