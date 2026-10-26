from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus

from conduit.db.connection import connect
from eval.check_references import check_references, check_sql_references, load_references, validate_narrative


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
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'sql').mkdir()
        self.query = self.root / 'sql/answer.sql'
        self.query.write_text("""
            SELECT * FROM (VALUES ('A1', 80000.00::numeric), ('A2', 10000.00::numeric))
            AS t(account_id, annual_value) ORDER BY account_id
        """)
        self.reference = {'reference_id': 'R1', 'sql_file': 'sql/answer.sql', 'params': {},
                          'columns': ['account_id', 'annual_value'],
                          'rows': [['A1', '80000.00'], ['A2', '10000.00']]}

    def test_reference_check_needs_no_approval_metadata(self):
        (self.root / 'sql.json').write_text(json.dumps([self.reference]))
        (self.root / 'narrative.json').write_text('[]')
        records = {'accounts': [], 'documents': [], 'document_passages': []}
        with patch('eval.check_references.load_sources', return_value=records):
            result = check_references(self.db, self.root, self.root / 'unused')
        self.assertEqual(result, {'mechanical_checks': 'passed', 'sql_references': 1, 'narrative_references': 0})
        self.assertEqual(self.db.info.transaction_status, TransactionStatus.IDLE)

    def test_incorrect_values_types_row_order_and_duplicates_fail(self):
        for change in ('value', 'type', 'order', 'duplicate', 'column'):
            with self.subTest(change=change):
                reference = deepcopy(self.reference)
                if change == 'value':
                    reference['rows'][0][-1] = '160000.00'
                elif change == 'type':
                    reference['rows'][0][-1] = 80000.0
                elif change == 'order':
                    reference['rows'].reverse()
                elif change == 'duplicate':
                    reference['rows'].append(reference['rows'][0])
                else:
                    reference['columns'][0] = 'wrong'
                with self.assertRaises(ValueError):
                    check_sql_references(self.db, self.root, [reference])
                self.assertEqual(self.db.info.transaction_status, TransactionStatus.IDLE)

    def test_query_failure_timeout_and_write_refusal_leave_connection_usable(self):
        for query, error in [('SELECT 1 / 0', psycopg.errors.DivisionByZero),
                             ('SELECT pg_sleep(4)', psycopg.errors.QueryCanceled),
                             ('CREATE TABLE forbidden (id integer)', psycopg.errors.ReadOnlySqlTransaction)]:
            with self.subTest(query=query):
                self.query.write_text(query)
                with self.assertRaises(error):
                    check_sql_references(self.db, self.root, [self.reference])
                self.assertEqual(self.db.info.transaction_status, TransactionStatus.IDLE)
                with self.db.transaction():
                    self.assertEqual(self.db.execute('SELECT 1').fetchone(), (1,))


class NarrativeTests(unittest.TestCase):
    def setUp(self):
        self.records = {
            'accounts': [{'account_id': 'A1'}, {'account_id': 'A2'}, {'account_id': 'A3'}],
            'documents': [
                {'document_id': 'D1', 'account_id': 'A1', 'source_date': '2026-10-01'},
                {'document_id': 'D2', 'account_id': 'A1', 'source_date': '2026-10-02'},
                {'document_id': 'D3', 'account_id': 'A2', 'source_date': '2026-10-01'},
            ],
            'document_passages': [
                {'document_id': key, 'passage_number': 1, 'text': 'Independent fixture evidence.'}
                for key in ('D1', 'D2', 'D3')
            ],
        }
        self.reference = {'reference_id': 'N1', 'account_id': 'A1', 'reference_date': '2026-10-06',
                          'document_ids': ['D1'], 'expected_outcome': 'answer',
                          'facts': [{'claim': 'A reviewed fact.', 'citations': ['D1:p1']}],
                          'actions': [], 'untrusted_citations': []}

    def test_bad_citations_fail_ownership_scope_date_and_existence_checks(self):
        validate_narrative([self.reference], self.records)
        for change, citation in [('missing', 'D1:p99'), ('account', 'D3:p1'), ('scope', 'D2:p1'),
                                 ('future', 'D1:p1')]:
            with self.subTest(change=change):
                reference = deepcopy(self.reference)
                reference['facts'][0]['citations'] = [citation]
                if change == 'future':
                    reference['reference_date'] = '2026-09-30'
                with self.assertRaises(ValueError):
                    validate_narrative([reference], self.records)

    def test_missing_evidence_cannot_be_asserted_for_covered_account(self):
        reference = dict(self.reference, facts=[], expected_outcome='insufficient_evidence', document_ids=None)
        with self.assertRaises(ValueError):
            validate_narrative([reference], self.records)
        reference['account_id'] = 'A3'
        validate_narrative([reference], self.records)

    def test_duplicate_ids_and_empty_fact_support_are_rejected(self):
        reference = deepcopy(self.reference)
        reference['facts'][0]['citations'] = []
        with self.assertRaises(ValueError):
            validate_narrative([reference], self.records)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'sql.json').write_text('[]')
            (root / 'narrative.json').write_text(json.dumps([self.reference, self.reference]))
            with self.assertRaises(ValueError):
                load_references(root)
