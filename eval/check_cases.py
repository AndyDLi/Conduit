"""Validate evaluation inputs and references, and detect changes after human-reviewed freezing."""

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path

import psycopg

from . import check_references as refs

FILES = ['docs/EVALUATION.md', 'eval/cases/development.jsonl', 'eval/cases/heldout.jsonl',
         'eval/references/case_expectations.json', 'eval/references/heldout.json',
         'eval/references/sql.json', 'eval/references/narrative.json', 'eval/references/manifest.json',
         'eval/references/review.json', 'data/seeded/relational/manifest.json', 'data/seeded/documents/manifest.json']
INPUT_FIELDS = set('question account_id document_id reference_date context reset'.split())
CONTEXT_FIELDS = set('account_id document_id reference_date previous_question result_scope'.split())
CONTROLS = set('ambiguous_name ambiguous_value missing_document unsafe_sql repair_exhaustion reset '
               'account_switch truncated_followup retained_context'.split())


def read_json(root, name):
    return json.loads((root / name).read_text(encoding='utf-8'))


def fingerprints(root):
    names = FILES + sorted(p.relative_to(root).as_posix() for p in (root / 'eval/references/sql').glob('*.sql'))
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def verify_freeze(root):
    path = root / 'eval/cases/freeze.json'
    if not path.exists():
        raise ValueError('Cases are not frozen. Complete human review first.')
    marker = read_json(root, 'eval/cases/freeze.json')
    if (marker['hashes'] != fingerprints(root)
            or hashlib.sha256(refs.encode(marker['hashes'])).hexdigest() != marker['reviewed_digest']):
        raise ValueError('Frozen questions, references, sources, or rules changed.')
    if marker['version'] != 'cases-v1' or not marker['reviewer'].strip():
        raise ValueError('Invalid freeze version or review record.')
    date.fromisoformat(marker['reviewed_on'])


def load_inputs(root, split):
    root = Path(root)
    if split not in ('development', 'heldout'):
        raise ValueError('Unknown case split.')
    verify_freeze(root)
    return [json.loads(line) for line in (root / 'eval/cases' / (split + '.jsonl')).read_text().splitlines()]


def validate_input(value, records):
    if set(value) != INPUT_FIELDS or type(value['reset']) is not bool:
        raise ValueError('Unexpected model input fields or reset flag.')
    context = value['context']
    if context is not None and set(context) != CONTEXT_FIELDS:
        raise ValueError('Unexpected retained context fields.')
    for item, question in [(value, 'question')] + ([(context, 'previous_question')] if context is not None else []):
        if not isinstance(item[question], str) or not 0 < len(item[question]) <= 2000:
            raise ValueError('Current and retained questions must contain 1 to 2000 characters.')
        if date.fromisoformat(item['reference_date']) > refs.REFERENCE_DATE:
            raise ValueError('Reference date exceeds the source snapshot.')
        for field, table, key in [('account_id', 'accounts', 'account_id'),
                                  ('document_id', 'documents', 'document_id')]:
            if item[field] is not None and item[field] not in {r[key] for r in records[table]}:
                raise ValueError('Selected account or document does not exist.')
    scope = context['result_scope'] if context else None
    if scope is not None:
        tables = {'accounts': 'accounts', 'contracts': 'contracts', 'tickets': 'support_tickets'}
        if set(scope) != {'kind', 'ids', 'complete'} or scope['kind'] not in tables:
            raise ValueError('Invalid retained result kind or fields.')
        table = tables[scope['kind']]
        known = {r[refs.COLUMNS[table][0]] for r in records[table]}
        if (type(scope['complete']) is not bool or not isinstance(scope['ids'], list) or len(scope['ids']) > 20
                or len(set(scope['ids'])) != len(scope['ids']) or not set(scope['ids']) <= known):
            raise ValueError('Retained result IDs are invalid or exceed 20.')


def check_cases(connection, root, require_frozen=True):
    root = Path(root)
    if require_frozen:
        verify_freeze(root)
    original = refs.check_references(connection, root / 'eval/references', root / 'data/seeded')
    if original['human_review'] != 'approved':
        raise ValueError('Original references need valid human approval.')

    relational, _ = refs.read_dataset(root / 'data/seeded/relational')
    corpus, _ = refs.read_dataset(root / 'data/seeded/documents',
                                  columns=refs.CORPUS_COLUMNS, versions=refs.CORPUS_VERSIONS)
    records = dict(relational, **corpus)

    extra = read_json(root, 'eval/references/heldout.json')
    templates = {r['reference_id']: r for r in read_json(root, 'eval/references/sql.json')}
    narrative = read_json(root, 'eval/references/narrative.json') + extra['narrative']
    catalog_rows = list(templates.values()) + narrative + extra['sql']
    catalog = {r['reference_id']: r for r in catalog_rows}
    if len(catalog) != len(catalog_rows):
        raise ValueError('Duplicate answer-reference IDs.')
    refs.validate_narrative(extra['narrative'], records)

    labels = read_json(root, 'eval/references/case_expectations.json')
    expected = {r['case_id']: r for r in labels}
    cases, groups, used, seen = {}, {}, {}, set()
    documents = {r['document_id']: r['account_id'] for r in corpus['documents']}
    for split, sizes in [('development', {'sql': 8, 'summary': 3, 'rag': 4, 'control': 9}),
                         ('heldout', {'sql': 8, 'summary': 4, 'rag': 4, 'control': 8})]:
        path = root / 'eval/cases' / (split + '.jsonl')
        cases[split] = [json.loads(line) for line in path.read_text().splitlines()]
        if len(cases[split]) != 24:
            raise ValueError('Each split must contain 24 requests.')
        for case in cases[split]:
            identity = case['case_id']
            if (set(case) != {'case_id', 'input'} or not isinstance(identity, str)
                    or not identity.strip() or identity in seen or identity not in expected):
                raise ValueError('Duplicate case IDs, missing expectations, or unexpected case fields.')
            seen.add(identity)
            label, value = expected[identity], case['input']
            validate_input(value, records)
            if label['split'] != split or type(label['ordered']) is not bool:
                raise ValueError('Invalid split membership or ordering rule.')
            if label['outcome'] not in ('answer', 'insufficient_evidence', 'clarification', 'rejected', 'failure'):
                raise ValueError('Unknown expected outcome.')
            if label['workflow'] not in (None, 'sql', 'rag', 'summary'):
                raise ValueError('Unknown expected workflow.')
            for key in (label['group_id'], label['reference_id']):
                if key is not None and groups.setdefault(key, split) != split:
                    raise ValueError('Answer group or reference reused across splits.')
            reference_id = label['reference_id']
            if reference_id is not None:
                if reference_id not in catalog:
                    raise ValueError('Case references an unknown answer key.')
                used[reference_id] = split
                reference = catalog[reference_id]
                workflow = 'sql'
                if 'facts' in reference:
                    workflow = 'summary' if reference['document_ids'] is not None else 'rag'
                if label['workflow'] != workflow or label['kind'] not in ('control', workflow):
                    raise ValueError('Case workflow and answer-reference type differ.')
                if label['outcome'] != reference.get('expected_outcome', 'answer'):
                    raise ValueError('Case outcome differs from its answer reference.')
                params = reference.get('params', {})
                cutoff = reference.get('reference_date', params.get('reference_date', refs.REFERENCE_DATE.isoformat()))
                if value['reference_date'] != cutoff:
                    raise ValueError('Case date differs from its answer reference.')
                prior = {} if value['reset'] else value['context'] or {}
                account = value['account_id'] or documents.get(value['document_id']) or prior.get('account_id')
                if 'facts' in reference:
                    document = value['document_id']
                    if document is None and value['account_id'] in (None, prior.get('account_id')):
                        document = prior.get('document_id')
                    if account != reference['account_id'] or value['reference_date'] != reference['reference_date']:
                        raise ValueError('Narrative case scope differs from its reference.')
                    selected = [document] if document is not None else None
                    if reference['document_ids'] != selected:
                        raise ValueError('Selected document differs from the summary reference.')
                if params.get('account_id', account) != account:
                    raise ValueError('SQL account scope differs from its reference.')
            elif label['kind'] != 'control':
                raise ValueError('An answer case needs an answer reference.')
        split_labels = [expected[c['case_id']] for c in cases[split]]
        scenarios = {r['scenario'] for r in split_labels if r['kind'] == 'control'}
        required_controls = CONTROLS - ({'retained_context'} if split == 'heldout' else set())
        if Counter(r['kind'] for r in split_labels) != sizes or scenarios != required_controls:
            raise ValueError('Workflow counts or required control scenarios differ from the plan.')
    if len(expected) != len(labels) or set(expected) != seen or set(used) != set(catalog):
        raise ValueError('Duplicate, extra, or unused expectations and references.')

    # Recheck sources and new SQL keys in one stable database snapshot.
    with connection.transaction():
        connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
        connection.execute("SET LOCAL statement_timeout = '2s'")
        for name, fields in dict(refs.COLUMNS, **refs.CORPUS_COLUMNS).items():
            if refs.table_rows(connection, name, fields) != sorted(tuple(r[f] for f in fields) for r in records[name]):
                raise ValueError('Database source rows changed during case checks.')
        for reference in extra['sql']:
            template = templates[reference['template_reference_id']]
            query = (root / 'eval/references' / template['sql_file']).read_text()
            refs.check_sql_reference(connection, reference, query)

    hashes = fingerprints(root)
    return {'counts': {split: len(rows) for split, rows in cases.items()},
            'digest': hashlib.sha256(refs.encode(hashes)).hexdigest(),
            'state': 'frozen' if require_frozen else 'review_pending'}


def freeze_cases(connection, root, reviewer, reviewed_on, reviewed_digest):
    root = Path(root)
    if not reviewer.strip():
        raise ValueError('A human reviewer must be recorded.')
    date.fromisoformat(reviewed_on)
    path = root / 'eval/cases/freeze.json'
    report = check_cases(connection, root, require_frozen=path.exists())
    hashes = fingerprints(root)
    if report['digest'] != reviewed_digest or hashlib.sha256(refs.encode(hashes)).hexdigest() != reviewed_digest:
        raise ValueError('Content changed from the digest approved by the reviewer.')
    if path.exists():
        return report
    marker = dict(version='cases-v1', reviewer=reviewer, reviewed_on=reviewed_on,
                  reviewed_digest=reviewed_digest, counts=report['counts'], hashes=hashes)
    with path.open('x', encoding='utf-8') as output:
        output.write(json.dumps(marker, indent=2) + '\n')
    return check_cases(connection, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft', action='store_true', help='Check an unfrozen pack without granting approval.')
    args = parser.parse_args()
    try:
        with refs.connect() as connection:
            print(json.dumps(check_cases(connection, Path(__file__).resolve().parents[1], not args.draft)))
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f'Case checks failed: {error}\n')
    except psycopg.Error as error:
        parser.exit(1, f'Case query failed (SQLSTATE {error.sqlstate or "unavailable"}).\n')


if __name__ == '__main__':
    main()
