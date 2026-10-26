"""Load evaluation inputs separately from labels and check their reference mappings."""

from datetime import date
import json
from pathlib import Path
import sys

import psycopg

from conduit.db.connection import connect
from conduit.seed.generate import REFERENCE_DATE
from .check_references import check_sql_references, load_references, load_sources, validate_narrative

INPUT_FIELDS = ('question', 'account_id', 'document_id', 'reference_date', 'context', 'reset')
CONTEXT_FIELDS = ('account_id', 'document_id', 'reference_date', 'previous_question', 'result_scope')


def load_inputs(root, split):
    if split not in ('development', 'heldout'):
        raise ValueError('Unknown case split.')
    path = Path(root) / 'eval/cases' / (split + '.jsonl')
    cases = []
    for line in path.read_text(encoding='utf-8').splitlines():
        case = json.loads(line)
        value = {key: case['input'][key] for key in INPUT_FIELDS}
        if value['context'] is not None:
            context = {key: value['context'][key] for key in CONTEXT_FIELDS}
            if context['result_scope'] is not None:
                context['result_scope'] = {key: context['result_scope'][key] for key in ('kind', 'ids', 'complete')}
            value['context'] = context
        cases.append({'case_id': case['case_id'], 'input': value})
    return cases


def validate_cases(cases_by_split, expectations, references, records):
    expected = {r['case_id']: r for r in expectations}
    catalog = {r['reference_id']: r for r in references}
    if len(expected) != len(expectations) or len(catalog) != len(references):
        raise ValueError('Duplicate expectation or reference IDs.')
    documents = {r['document_id']: r['account_id'] for r in records['documents']}
    accounts = {r['account_id'] for r in records['accounts']}
    groups, seen, used = {}, set(), set()
    for split, cases in cases_by_split.items():
        if split not in ('development', 'heldout'):
            raise ValueError('Unknown case split.')
        for case in cases:
            identity, value = case['case_id'], case['input']
            if not isinstance(identity, str) or not identity.strip() or identity in seen or identity not in expected:
                raise ValueError('Duplicate case IDs or missing expectations.')
            seen.add(identity)
            label = expected[identity]
            if label['split'] != split or type(label['ordered']) is not bool or type(value['reset']) is not bool:
                raise ValueError('Invalid split membership, ordering, or reset flag.')
            if label['outcome'] not in ('answer', 'insufficient_evidence', 'clarification', 'rejected', 'failure'):
                raise ValueError('Unknown expected outcome.')
            if label['workflow'] not in (None, 'sql', 'rag', 'summary'):
                raise ValueError('Unknown expected workflow.')
            context = value['context']
            for item, question in [(value, 'question')] + ([(context, 'previous_question')] if context else []):
                if not isinstance(item[question], str) or not item[question].strip():
                    raise ValueError('A case question must contain text.')
                if date.fromisoformat(item['reference_date']) > REFERENCE_DATE:
                    raise ValueError('Reference date exceeds the source snapshot.')
                if item['account_id'] is not None and item['account_id'] not in accounts:
                    raise ValueError('Selected account does not exist.')
                if item['document_id'] is not None and item['document_id'] not in documents:
                    raise ValueError('Selected document does not exist.')
            if context and context['result_scope'] is not None:
                scope = context['result_scope']
                tables = {'accounts': ('accounts', 'account_id'), 'contracts': ('contracts', 'contract_id'),
                          'tickets': ('support_tickets', 'ticket_id')}
                if scope['kind'] not in tables or type(scope['complete']) is not bool:
                    raise ValueError('Invalid retained result kind or completeness.')
                table, key = tables[scope['kind']]
                ids = scope['ids']
                if (not isinstance(ids, list)
                        or len(ids) != len(set(ids))
                        or not set(ids) <= {r[key] for r in records[table]}):
                    raise ValueError('Invalid retained result IDs.')
            for field in ('group_id', 'reference_id'):
                key = label[field]
                if key is not None and groups.setdefault((field, key), split) != split:
                    raise ValueError('Answer group or reference reused across splits.')
            reference_id = label['reference_id']
            if reference_id is None:
                if label['kind'] != 'control':
                    raise ValueError('An answer case needs an answer reference.')
                continue
            if reference_id not in catalog:
                raise ValueError('Case references an unknown answer key.')
            used.add(reference_id)
            reference = catalog[reference_id]
            workflow = 'sql'
            if 'facts' in reference:
                workflow = 'summary' if reference['document_ids'] is not None else 'rag'
            if label['workflow'] != workflow or label['kind'] not in ('control', workflow):
                raise ValueError('Case workflow and answer-reference type differ.')
            if label['outcome'] != reference.get('expected_outcome', 'answer'):
                raise ValueError('Case outcome differs from its answer reference.')
            params = reference.get('params', {})
            cutoff = reference.get('reference_date', params.get('reference_date', REFERENCE_DATE.isoformat()))
            if value['reference_date'] != cutoff:
                raise ValueError('Case date differs from its answer reference.')
            prior = {} if value['reset'] else context or {}
            account = value['account_id'] or documents.get(value['document_id']) or prior.get('account_id')
            if 'facts' in reference:
                document = value['document_id']
                if document is None and value['account_id'] in (None, prior.get('account_id')):
                    document = prior.get('document_id')
                selected = [document] if document is not None else None
                if account != reference['account_id'] or reference['document_ids'] != selected:
                    raise ValueError('Narrative case scope differs from its reference.')
            if params.get('account_id', account) != account:
                raise ValueError('SQL account scope differs from its reference.')
    if set(expected) != seen or used != set(catalog):
        raise ValueError('Extra or unused expectations and references.')
    return {split: len(cases) for split, cases in cases_by_split.items()}


def check_cases(connection, root):
    root = Path(root)
    directory = root / 'eval/references'
    records = load_sources(root / 'data/seeded')
    sql_references, narrative = load_references(directory, include_heldout=True)
    validate_narrative(narrative, records)
    cases = {split: load_inputs(root, split) for split in ('development', 'heldout')}
    expectations = json.loads((directory / 'case_expectations.json').read_text(encoding='utf-8'))
    counts = validate_cases(cases, expectations, sql_references + narrative, records)
    check_sql_references(connection, directory, sql_references)
    return {'mechanical_checks': 'passed', 'counts': counts}


def main():
    try:
        with connect() as connection:
            result = check_cases(connection, Path(__file__).resolve().parents[1])
        print(json.dumps(result, sort_keys=True))
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        print(f'Case checks failed: {error}', file=sys.stderr)
        return 1
    except psycopg.Error as error:
        print(f'Case query failed (SQLSTATE {error.sqlstate or "unavailable"}).', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
