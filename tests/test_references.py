from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus

from eval.check_references import check_references
from conduit.corpus.load import load_corpus
from conduit.db.bootstrap import bootstrap
from conduit.db.connection import connect
from conduit.seed.load import load_dataset

ROOT = Path(__file__).resolve().parents[1]


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        admin = connect()
        admin.autocommit = True
        self.addCleanup(admin.close)
        name = 'conduit_test_' + uuid4().hex
        admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        self.addCleanup(admin.execute, sql.SQL('DROP DATABASE {}').format(sql.Identifier(name)))
        self.db = psycopg.connect(dbname=name, connect_timeout=5)
        self.addCleanup(self.db.close)
        bootstrap(self.db)
        self.data = ROOT / 'data/seeded'
        load_dataset(self.db, self.data / 'relational')
        load_corpus(self.db, self.data / 'documents', self.data / 'relational')
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.references = Path(temp.name) / 'references'
        shutil.copytree(ROOT / 'eval/references', self.references)
        self.write('review.json', {
            'status': 'pending', 'reference_digest': None, 'reviewer': None, 'reviewed_on': None,
        })

    def read(self, name):
        return json.loads((self.references / name).read_text())

    def write(self, name, value):
        (self.references / name).write_text(json.dumps(value), encoding='utf-8')

    def check(self):
        return check_references(self.db, self.references, self.data)

    def test_checks_exact_answers_preserves_files_and_requires_human_review(self):
        before = {str(p): p.read_bytes() for p in self.references.rglob('*') if p.is_file()}
        result = self.check()
        self.assertEqual(result['sql_references'], 8)
        self.assertEqual(result['narrative_references'], 7)
        self.assertEqual(result['human_review'], 'pending')
        self.assertEqual(len(result['reference_digest']), 64)
        self.assertEqual(self.check(), result)
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.references.rglob('*') if p.is_file()})
        self.assertEqual(self.db.info.transaction_status, TransactionStatus.IDLE)
        self.assertEqual(load_dataset(self.db, self.data / 'relational')['status'], 'unchanged')
        self.assertEqual(
            load_corpus(self.db, self.data / 'documents', self.data / 'relational')['status'],
            'unchanged',
        )

    def test_incorrect_values_types_row_order_and_duplicates_fail(self):
        original = self.read('sql.json')
        for change in ('value', 'type', 'order', 'duplicate', 'column'):
            with self.subTest(change=change):
                records = deepcopy(original)
                if change == 'value':
                    records[0]['rows'][0][-1] = '160000.00'
                elif change == 'type':
                    records[0]['rows'][0][-1] = 80000.0
                elif change == 'order':
                    records[0]['rows'].reverse()
                elif change == 'duplicate':
                    records[0]['rows'].append(records[0]['rows'][0])
                else:
                    records[0]['columns'][0] = 'wrong'
                self.write('sql.json', records)
                with self.assertRaisesRegex(ValueError, 'SQL-R01'):
                    self.check()
                self.assertEqual(self.db.info.transaction_status, TransactionStatus.IDLE)

    def test_changed_sources_and_database_rows_fail(self):
        manifest = self.read('manifest.json')
        self.write('manifest.json', dict(manifest, relational_dataset_id='wrong'))
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.check()
        self.write('manifest.json', manifest)
        with self.db.transaction():
            self.db.execute("UPDATE accounts SET name='Wrong' WHERE account_id='A000001'")
        with self.assertRaisesRegex(ValueError, 'Database.*accounts'):
            self.check()
        with self.db.transaction():
            self.db.execute("UPDATE accounts SET name='Northstar' WHERE account_id='A000001'")
        self.assertEqual(self.check()['human_review'], 'pending')

    def test_bad_citations_fail_ownership_scope_date_and_existence_checks(self):
        original = self.read('narrative.json')
        for change in ('missing', 'account', 'scope', 'future'):
            with self.subTest(change=change):
                records = deepcopy(original)
                if change == 'missing':
                    records[0]['facts'][0]['citations'] = ['D000001-N:p99']
                elif change == 'account':
                    records[0]['facts'][0]['citations'] = ['D000002-N:p1']
                elif change == 'scope':
                    records[0]['facts'][0]['citations'] = ['D000001-M:p1']
                else:
                    records[0]['reference_date'] = '2026-08-20'
                self.write('narrative.json', records)
                with self.assertRaisesRegex(ValueError, 'NAR-R01'):
                    self.check()

    def test_missing_evidence_cannot_be_asserted_for_covered_account(self):
        records = self.read('narrative.json')
        records[-1]['account_id'] = 'A000001'
        self.write('narrative.json', records)
        with self.assertRaises(ValueError):
            self.check()

    def test_duplicate_ids_and_empty_fact_support_are_rejected(self):
        records = self.read('narrative.json')
        records[1]['reference_id'] = records[0]['reference_id']
        self.write('narrative.json', records)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.check()
        records[1]['reference_id'] = 'NAR-R02'
        records[0]['facts'][0]['citations'] = []
        self.write('narrative.json', records)
        with self.assertRaisesRegex(ValueError, 'NAR-R01'):
            self.check()

    def test_review_is_bound_to_content_digest(self):
        digest = self.check()['reference_digest']
        review = {
            'status': 'approved', 'reference_digest': digest,
            'reviewer': 'Test reviewer', 'reviewed_on': '2026-10-25',
        }
        self.write('review.json', review)
        self.assertEqual(self.check()['human_review'], 'approved')
        records = self.read('narrative.json')
        records[0]['facts'][0]['claim'] += ' Changed wording.'
        self.write('narrative.json', records)
        self.assertEqual(self.check()['human_review'], 'pending')
        self.assertNotEqual(self.check()['reference_digest'], digest)

    def test_query_failure_timeout_and_write_refusal_leave_connection_usable(self):
        path = self.references / self.read('sql.json')[0]['sql_file']
        original = path.read_bytes()
        for query, error in [
            ('SELECT 1 / 0', psycopg.errors.DivisionByZero),
            ('SELECT pg_sleep(4)', psycopg.errors.QueryCanceled),
            ("UPDATE accounts SET name='Changed'", psycopg.errors.ReadOnlySqlTransaction),
        ]:
            with self.subTest(query=query):
                path.write_text(query)
                started = time.monotonic()
                with self.assertRaises(error):
                    self.check()
                self.assertLess(time.monotonic() - started, 3.5)
                self.assertEqual(self.db.info.transaction_status, TransactionStatus.IDLE)
        path.write_bytes(original)
        self.assertEqual(self.check()['sql_references'], 8)
