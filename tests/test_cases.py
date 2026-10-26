from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from uuid import uuid4

import psycopg
from psycopg import sql

from eval.check_cases import check_cases, freeze_cases, load_inputs
from conduit.corpus.load import load_corpus
from conduit.db.bootstrap import bootstrap
from conduit.db.connection import connect
from conduit.seed.load import load_dataset

ROOT = Path(__file__).resolve().parents[1]


class CaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        admin = connect()
        admin.autocommit = True
        cls.addClassCleanup(admin.close)
        name = 'conduit_test_' + uuid4().hex
        admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        cls.addClassCleanup(admin.execute, sql.SQL('DROP DATABASE {}').format(sql.Identifier(name)))
        cls.db = psycopg.connect(dbname=name, connect_timeout=5)
        cls.addClassCleanup(cls.db.close)
        bootstrap(cls.db)
        load_dataset(cls.db, ROOT / 'data/seeded/relational')
        load_corpus(cls.db, ROOT / 'data/seeded/documents', ROOT / 'data/seeded/relational')

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        shutil.copytree(ROOT / 'eval', self.root / 'eval', ignore=shutil.ignore_patterns('__pycache__'))
        self.freeze_path = self.root / 'eval/cases/freeze.json'
        self.freeze_path.unlink(missing_ok=True)
        (self.root / 'docs').mkdir()
        shutil.copy(ROOT / 'docs/EVALUATION.md', self.root / 'docs/EVALUATION.md')
        (self.root / 'data').symlink_to(ROOT / 'data', target_is_directory=True)

    def read(self, name):
        path = self.root / name
        if path.suffix == '.jsonl':
            return [json.loads(line) for line in path.read_text().splitlines()]
        return json.loads(path.read_text())

    def write(self, name, value):
        path = self.root / name
        content = ''.join(json.dumps(r) + '\n' for r in value) if path.suffix == '.jsonl' else json.dumps(value)
        path.write_text(content, encoding='utf-8')

    def check(self, frozen=False):
        return check_cases(self.db, self.root, require_frozen=frozen)

    def test_pack_is_ready_but_requires_explicit_review_before_freezing(self):
        result = self.check()
        self.assertEqual(result['counts'], {'development': 24, 'heldout': 24})
        self.assertEqual(result['state'], 'review_pending')
        self.assertFalse(self.freeze_path.exists())
        with self.assertRaisesRegex(ValueError, 'frozen'):
            self.check(frozen=True)
        with self.assertRaises(ValueError):
            freeze_cases(self.db, self.root, '', '2026-10-25', self.check()['digest'])

    def test_duplicate_ids_missing_labels_and_unknown_references_fail(self):
        source = self.read('eval/cases/development.jsonl')
        broken = deepcopy(source)
        broken[1]['case_id'] = broken[0]['case_id']
        self.write('eval/cases/development.jsonl', broken)
        with self.assertRaises(ValueError):
            self.check()
        self.write('eval/cases/development.jsonl', source)
        labels = self.read('eval/references/case_expectations.json')
        original = deepcopy(labels)
        labels.pop()
        self.write('eval/references/case_expectations.json', labels)
        with self.assertRaises(ValueError):
            self.check()
        original[0]['reference_id'] = 'missing'
        self.write('eval/references/case_expectations.json', original)
        with self.assertRaises(ValueError):
            self.check()

    def test_an_answer_group_cannot_cross_splits(self):
        labels = self.read('eval/references/case_expectations.json')
        next(label for label in labels if label['split'] == 'heldout')['group_id'] = labels[0]['group_id']
        self.write('eval/references/case_expectations.json', labels)
        with self.assertRaisesRegex(ValueError, 'split'):
            self.check()

    def test_model_inputs_reject_expected_labels_at_both_levels(self):
        original = self.read('eval/cases/development.jsonl')
        for target in ('input', 'context'):
            cases = deepcopy(original)
            if target == 'context':
                cases[0]['input']['context'] = {
                    'account_id': 'A000001', 'document_id': None, 'reference_date': '2026-10-20',
                    'previous_question': 'Show contracts.', 'result_scope': None,
                }
                cases[0]['input']['context']['expected_workflow'] = 'sql'
            else:
                cases[0]['input']['expected_workflow'] = 'sql'
            self.write('eval/cases/development.jsonl', cases)
            with self.assertRaises(ValueError):
                self.check()

    def test_question_and_retained_result_bounds_are_checked(self):
        original = self.read('eval/cases/development.jsonl')
        for change in ('question', 'history', 'ids'):
            cases = deepcopy(original)
            if change == 'question':
                cases[0]['input']['question'] = 'x' * 2001
            else:
                cases[0]['input']['context'] = {
                    'account_id': 'A000001', 'document_id': None, 'reference_date': '2026-10-20',
                    'previous_question': 'x' * 2001 if change == 'history' else 'Show accounts.',
                    'result_scope': {'kind': 'accounts', 'ids': [f'A{i:06d}' for i in range(1, 22)],
                                     'complete': False} if change == 'ids' else None,
                }
            self.write('eval/cases/development.jsonl', cases)
            with self.assertRaises(ValueError):
                self.check()

    def test_new_sql_rows_and_narrative_support_are_verified(self):
        original = self.read('eval/references/heldout.json')
        for change in ('sql', 'citation', 'claim', 'action'):
            keys = deepcopy(original)
            if change == 'sql':
                keys['sql'][0]['rows'][0][-1] = '999.00'
            elif change == 'citation':
                keys['narrative'][0]['facts'][0]['citations'] = ['D000002-N:p1']
            elif change == 'claim':
                del keys['narrative'][0]['facts'][0]['claim']
            else:
                del keys['narrative'][0]['actions'][0]['task']
            self.write('eval/references/heldout.json', keys)
            with self.assertRaises(ValueError):
                self.check()

    def test_summary_scope_must_match_its_reference(self):
        cases = self.read('eval/cases/development.jsonl')
        cases[8]['input']['account_id'] = 'A000002'
        self.write('eval/cases/development.jsonl', cases)
        with self.assertRaises(ValueError):
            self.check()

    def test_frozen_loading_returns_only_inputs_and_preserves_files(self):
        freeze_cases(self.db, self.root, 'Test reviewer', '2026-10-25', self.check()['digest'])
        before = self.freeze_path.read_bytes()
        self.assertEqual(self.check(frozen=True)['state'], 'frozen')
        inputs = load_inputs(self.root, 'development')
        self.assertEqual(len(inputs), 24)
        self.assertEqual(set(inputs[0]), {'case_id', 'input'})
        self.assertEqual(set(inputs[0]['input']),
                         {'question', 'account_id', 'document_id', 'reference_date', 'context', 'reset'})
        freeze_cases(self.db, self.root, 'Test reviewer', '2026-10-25', self.check()['digest'])
        self.assertEqual(before, self.freeze_path.read_bytes())

    def test_frozen_question_answer_and_rule_edits_are_detected(self):
        freeze_cases(self.db, self.root, 'Test reviewer', '2026-10-25', self.check()['digest'])
        for name in ('eval/cases/heldout.jsonl', 'eval/references/heldout.json', 'docs/EVALUATION.md'):
            path = self.root / name
            before = path.read_bytes()
            path.write_bytes(before + b' ')
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.check(frozen=True)
            with self.assertRaises(ValueError):
                load_inputs(self.root, 'heldout')
            path.write_bytes(before)

    def test_rag_document_scope_and_sql_reference_date_must_match_keys(self):
        original = self.read('eval/cases/development.jsonl')
        for change in ('document', 'date'):
            cases = deepcopy(original)
            if change == 'document':
                cases[11]['input']['document_id'] = 'D000002-N'
            else:
                cases[0]['input']['reference_date'] = '2026-10-19'
            self.write('eval/cases/development.jsonl', cases)
            with self.assertRaises(ValueError):
                self.check()

    def test_answer_reference_type_and_outcome_must_match_the_case(self):
        original = self.read('eval/references/case_expectations.json')
        labels = deepcopy(original)
        sql = next(r for r in labels if r['reference_id'] == 'HSQL-R04')
        rag = next(r for r in labels if r['reference_id'] == 'HNAR-R05')
        sql['reference_id'], rag['reference_id'] = rag['reference_id'], sql['reference_id']
        self.write('eval/references/case_expectations.json', labels)
        with self.assertRaises(ValueError):
            self.check()
        labels = deepcopy(original)
        next(r for r in labels if r['reference_id'] == 'NAR-R07')['outcome'] = 'answer'
        self.write('eval/references/case_expectations.json', labels)
        with self.assertRaises(ValueError):
            self.check()

    def test_a_summary_cannot_be_relabeled_as_rag_or_no_workflow(self):
        original = self.read('eval/references/case_expectations.json')
        for workflow in ('rag', None):
            labels = deepcopy(original)
            next(r for r in labels if r['case_id'] == 'DEV-09')['workflow'] = workflow
            self.write('eval/references/case_expectations.json', labels)
            with self.assertRaises(ValueError):
                self.check()

    def test_freezing_rejects_content_changed_after_human_review(self):
        reviewed_digest = self.check()['digest']
        path = self.root / 'docs/EVALUATION.md'
        path.write_text(path.read_text() + '\nChanged after review.\n')
        with self.assertRaises(ValueError):
            freeze_cases(self.db, self.root, 'Test reviewer', '2026-10-25', reviewed_digest)
        self.assertFalse(self.freeze_path.exists())

    def test_narrative_request_date_must_match_reference(self):
        cases = self.read('eval/cases/development.jsonl')
        selected = next(case for case in cases if case['case_id'] == 'DEV-09')
        selected['input']['reference_date'] = '2026-10-19'
        self.write('eval/cases/development.jsonl', cases)
        with self.assertRaisesRegex(ValueError, 'date'):
            self.check()
