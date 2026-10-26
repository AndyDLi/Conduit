"""Check authored SQL answers and narrative citation links without approval machinery."""

from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import sys

import psycopg
from psycopg.pq import TransactionStatus

from conduit.corpus.generate import COLUMNS as CORPUS_COLUMNS, VERSIONS as CORPUS_VERSIONS
from conduit.db.connection import connect
from conduit.seed.artifacts import encode, read_dataset
from conduit.seed.generate import REFERENCE_DATE


def load_sources(data_directory):
    data = Path(data_directory)
    relational, _ = read_dataset(data / 'relational')
    corpus, _ = read_dataset(data / 'documents', columns=CORPUS_COLUMNS, versions=CORPUS_VERSIONS)
    return dict(relational, **corpus)


def load_references(reference_directory, include_heldout=False):
    directory = Path(reference_directory)
    sql_references = json.loads((directory / 'sql.json').read_text(encoding='utf-8'))
    narrative = json.loads((directory / 'narrative.json').read_text(encoding='utf-8'))
    if include_heldout:
        extra = json.loads((directory / 'heldout.json').read_text(encoding='utf-8'))
        templates = {r['reference_id']: r for r in sql_references}
        sql_references += [dict(r, sql_file=templates[r['template_reference_id']]['sql_file']) for r in extra['sql']]
        narrative += extra['narrative']
    identities = [r['reference_id'] for r in sql_references + narrative]
    if not identities or any(not isinstance(key, str) or not key.strip() for key in identities):
        raise ValueError('Reference IDs must be nonempty strings.')
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate reference IDs.')
    return sql_references, narrative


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


def check_sql_references(connection, reference_directory, references):
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise RuntimeError('Reference checks require an idle connection.')
    directory = Path(reference_directory)
    allowed = {'sql/' + p.name for p in (directory / 'sql').glob('*.sql')}
    with connection.transaction():
        connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
        connection.execute("SET LOCAL statement_timeout = '2s'")
        connection.execute("SET LOCAL lock_timeout = '2s'")
        for reference in references:
            if reference['sql_file'] not in allowed:
                raise ValueError('SQL file is outside the authored reference set.')
            if reference['params'].get('reference_date', REFERENCE_DATE.isoformat()) != REFERENCE_DATE.isoformat():
                raise ValueError('SQL reference date differs from the snapshot.')
            query = (directory / reference['sql_file']).read_text(encoding='utf-8')
            check_sql_reference(connection, reference, query)


def check_references(connection, reference_directory, data_directory):
    records = load_sources(data_directory)
    sql_references, narrative = load_references(reference_directory)
    validate_narrative(narrative, records)
    check_sql_references(connection, reference_directory, sql_references)
    return {'mechanical_checks': 'passed', 'sql_references': len(sql_references),
            'narrative_references': len(narrative)}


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
        print(f'Reference query failed (SQLSTATE {error.sqlstate or "unavailable"}).', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
