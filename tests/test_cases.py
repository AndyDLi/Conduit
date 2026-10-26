from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from conduit.db.connection import connect
from eval.check_cases import check_cases, load_inputs, validate_cases

ROOT = Path(__file__).resolve().parents[1]


class CaseTests(unittest.TestCase):
    def setUp(self):
        self.records = {'accounts': [{'account_id': 'A1'}, {'account_id': 'A2'}],
                        'documents': [{'document_id': 'D1', 'account_id': 'A1'},
                                      {'document_id': 'D2', 'account_id': 'A2'}]}
        self.references = [
            {'reference_id': 'S1', 'params': {'account_id': 'A1', 'reference_date': '2026-10-20'}},
            {'reference_id': 'N1', 'account_id': 'A1', 'document_ids': ['D1'],
             'reference_date': '2026-10-20', 'facts': [], 'expected_outcome': 'answer'},
            {'reference_id': 'N2', 'account_id': 'A2', 'document_ids': None,
             'reference_date': '2026-10-20', 'facts': [], 'expected_outcome': 'insufficient_evidence'},
        ]
        self.cases = {'development': [], 'heldout': []}
        self.labels = []
        for i, (split, workflow, account, document, reference, outcome) in enumerate([
            ('development', 'sql', 'A1', None, 'S1', 'answer'),
            ('development', 'summary', 'A1', 'D1', 'N1', 'answer'),
            ('heldout', 'rag', 'A2', None, 'N2', 'insufficient_evidence'),
            ('heldout', None, None, None, None, 'clarification'),
        ]):
            case_id = f'C{i}'
            self.cases[split].append({'case_id': case_id, 'input': {
                'question': 'An independent fixture question.', 'account_id': account, 'document_id': document,
                'reference_date': '2026-10-20', 'context': None, 'reset': False,
            }})
            self.labels.append({'case_id': case_id, 'split': split, 'ordered': False, 'workflow': workflow,
                                'kind': workflow or 'control', 'outcome': outcome,
                                'reference_id': reference, 'group_id': case_id})

    def check(self):
        return validate_cases(self.cases, self.labels, self.references, self.records)

    def test_duplicate_ids_missing_labels_and_unknown_references_fail(self):
        self.assertEqual(self.check(), {'development': 2, 'heldout': 2})
        self.cases['development'][1]['case_id'] = 'C0'
        with self.assertRaises(ValueError):
            self.check()
        self.cases['development'][1]['case_id'] = 'C1'
        label = self.labels.pop()
        with self.assertRaises(ValueError):
            self.check()
        self.labels.append(label)
        self.labels[0]['reference_id'] = 'missing'
        with self.assertRaises(ValueError):
            self.check()

    def test_an_answer_group_cannot_cross_splits(self):
        self.labels[2]['group_id'] = self.labels[0]['group_id']
        with self.assertRaisesRegex(ValueError, 'split'):
            self.check()

    def test_summary_scope_must_match_its_reference(self):
        self.cases['development'][1]['input']['account_id'] = 'A2'
        with self.assertRaises(ValueError):
            self.check()

    def test_document_scope_and_sql_and_narrative_dates_match_keys(self):
        baseline = deepcopy(self.cases)
        for change in ('document', 'sql_date', 'narrative_date'):
            with self.subTest(change=change):
                self.cases = deepcopy(baseline)
                if change == 'document':
                    self.cases['development'][1]['input']['document_id'] = 'D2'
                else:
                    index = 0 if change == 'sql_date' else 1
                    self.cases['development'][index]['input']['reference_date'] = '2026-10-19'
                with self.assertRaises(ValueError):
                    self.check()

    def test_workflow_and_outcome_match_reference(self):
        baseline = deepcopy(self.labels)
        for change in ('sql_to_rag', 'summary_to_rag', 'summary_to_none', 'missing_evidence'):
            with self.subTest(change=change):
                self.labels = deepcopy(baseline)
                if change == 'missing_evidence':
                    self.labels[2]['outcome'] = 'answer'
                else:
                    index = 0 if change == 'sql_to_rag' else 1
                    self.labels[index]['workflow'] = None if change == 'summary_to_none' else 'rag'
                with self.assertRaises(ValueError):
                    self.check()

    def test_real_pack_coverage_and_references(self):
        with connect() as connection:
            self.assertEqual(check_cases(connection, ROOT)['counts'], {'development': 24, 'heldout': 24})
        labels = json.loads((ROOT / 'eval/references/case_expectations.json').read_text())
        counts = {split: Counter(r['kind'] for r in labels if r['split'] == split)
                  for split in ('development', 'heldout')}
        self.assertEqual(counts['development'], {'sql': 8, 'summary': 3, 'rag': 4, 'control': 9})
        self.assertEqual(counts['heldout'], {'sql': 8, 'summary': 4, 'rag': 4, 'control': 8})
        controls = {'ambiguous_name', 'ambiguous_value', 'missing_document', 'unsafe_sql', 'repair_exhaustion',
                    'reset', 'account_switch', 'truncated_followup'}
        for split in counts:
            expected = controls | ({'retained_context'} if split == 'development' else set())
            self.assertEqual({r['scenario'] for r in labels if r['split'] == split and r['kind'] == 'control'},
                             expected)


class InputProjectionTests(unittest.TestCase):
    def test_load_inputs_without_freeze_excludes_labels(self):
        value = {'question': 'Show accounts.', 'account_id': 'A1', 'document_id': None,
                 'reference_date': '2026-10-20', 'reset': False, 'expected_workflow': 'sql',
                 'context': {'account_id': 'A1', 'document_id': None, 'reference_date': '2026-10-20',
                             'previous_question': 'Show accounts.', 'expected_answer': 'secret',
                             'result_scope': {'kind': 'accounts', 'ids': ['A1'], 'complete': True,
                                              'expected_answer': 'secret'}}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'eval/cases').mkdir(parents=True)
            (root / 'eval/cases/development.jsonl').write_text(
                json.dumps({'case_id': 'D1', 'input': value, 'expected_answer': 'secret'}) + '\n'
            )
            result = load_inputs(root, 'development')
            self.assertEqual(set(result[0]), {'case_id', 'input'})
            self.assertEqual(set(result[0]['input']),
                             {'question', 'account_id', 'document_id', 'reference_date', 'context', 'reset'})
            self.assertNotIn('expected', json.dumps(result))
            self.assertEqual(result[0]['input']['context']['result_scope'],
                             {'kind': 'accounts', 'ids': ['A1'], 'complete': True})
            with self.assertRaises(ValueError):
                load_inputs(root, 'unknown')
