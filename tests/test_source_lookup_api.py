import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
import psycopg
from psycopg import sql

from conduit import api
from conduit.db.bootstrap import bootstrap
from conduit.db.connection import connect


class SourceLookupApiTests(unittest.TestCase):
    def setUp(self):
        admin = self.enterContext(connect())
        admin.autocommit = True
        name = 'conduit_test_' + uuid4().hex
        database = sql.Identifier(name)
        admin.execute(sql.SQL('CREATE DATABASE {}').format(database))
        self.addCleanup(admin.execute, sql.SQL('DROP DATABASE {}').format(database))
        self.db = self.enterContext(psycopg.connect(dbname=name, connect_timeout=5, autocommit=True))
        bootstrap(self.db)
        self.db.execute("""
            INSERT INTO accounts VALUES
                ('A2', 'Delta Electronics', NULL), ('A1', 'Delta Air Lines', NULL), ('A3', 'No Docs 100%_ Ltd', NULL)
        """)
        self.db.execute("""
            INSERT INTO documents VALUES
                ('D2', 'A1', 'Review', 'meeting_summary', '2026-10-20'),
                ('D1', 'A1', 'Original note', 'account_note', '2026-10-15'),
                ('D3', 'A1', 'Later note', 'account_note', '2026-10-21'),
                ('D4', 'A2', 'Different Delta', 'support_document', '2026-10-19')
        """)
        self.db.execute("""
            INSERT INTO document_passages VALUES
                ('D1', 1, 'Earlier passage.'),
                ('D1', 2, 'The account asked for training.'),
                ('D4', 2, 'Another account asked for reporting.')
        """)
        self.enterContext(patch.dict('os.environ', {'PGDATABASE': name}))
        self.client = self.enterContext(TestClient(api.app))

    def test_accounts_support_literal_search_and_stable_pages(self):
        first = self.client.get('/accounts', params={'q': 'deLTa', 'limit': 1})
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json(), {'items': [{'account_id': 'A1', 'name': 'Delta Air Lines'}], 'next_offset': 1})
        second = self.client.get('/accounts', params={'q': 'deLTa', 'limit': 1, 'offset': 1})
        self.assertEqual(second.json(), {'items': [{'account_id': 'A2', 'name': 'Delta Electronics'}],
                                         'next_offset': None})
        for q in ('%_', 'A3'):
            with self.subTest(q=q):
                self.assertEqual(self.client.get('/accounts', params={'q': q}).json(), {
                    'items': [{'account_id': 'A3', 'name': 'No Docs 100%_ Ltd'}],
                    'next_offset': None,
                })

    def test_documents_filter_by_owner_and_inclusive_date_before_paging(self):
        first = self.client.get('/accounts/A1/documents', params={'limit': 1})
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json(), {'items': [dict(
            document_id='D1', title='Original note', document_type='account_note', source_date='2026-10-15',
        )], 'next_offset': 1})
        second = self.client.get('/accounts/A1/documents', params={'limit': 1, 'offset': 1})
        self.assertEqual(second.json(), {'items': [dict(
            document_id='D2', title='Review', document_type='meeting_summary', source_date='2026-10-20',
        )], 'next_offset': None})
        earlier = self.client.get('/accounts/A1/documents', params={'reference_date': '2026-10-14'})
        self.assertEqual(earlier.json(), {'items': [], 'next_offset': None})

    def test_documents_distinguish_empty_from_unknown_account(self):
        empty = self.client.get('/accounts/A3/documents')
        self.assertEqual(empty.status_code, 200)
        self.assertEqual(empty.json(), {'items': [], 'next_offset': None})
        unknown = self.client.get('/accounts/missing/documents')
        self.assertEqual(unknown.status_code, 404)
        self.assertEqual(unknown.json(), {'outcome': 'failure', 'reason': 'account_not_found'})

    def test_selector_inputs_are_bounded_before_opening_a_connection(self):
        with patch('conduit.db.connection.psycopg.connect') as db:
            for path in (
                '/accounts?limit=0', '/accounts?limit=101', '/accounts?offset=-1', '/accounts?offset=10001',
                '/accounts?q=%00', '/accounts?q=' + 'a' * 65, '/accounts/%20/documents',
                '/accounts/' + 'a' * 65 + '/documents', '/accounts/A1/documents?reference_date=20261020',
                '/accounts/A1/documents?reference_date=2026-02-29',
            ):
                with self.subTest(path=path):
                    response = self.client.get(path)
                    self.assertEqual(response.status_code, 422)
                    self.assertEqual(response.json(), {'outcome': 'rejected', 'reason': 'invalid_request'})
            db.assert_not_called()

    def test_lookup_reports_database_failure_without_connection_details(self):
        with (
            patch('conduit.db.connection.psycopg.connect',
                  side_effect=psycopg.OperationalError('private-connection-detail')),
            self.assertLogs('uvicorn.error', level='ERROR') as logs,
        ):
            response = self.client.get('/accounts')
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {'outcome': 'failure', 'reason': 'database_failed'})
        self.assertNotIn('private-connection-detail', '\n'.join(logs.output))

    def test_lookup_can_complete_while_inference_is_busy(self):
        with api.workflow_lock:
            response = self.client.get('/accounts', params={'q': 'A1'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['items'], [{'account_id': 'A1', 'name': 'Delta Air Lines'}])

    def test_citation_resolves_to_the_original_numbered_passage(self):
        response = self.client.get('/accounts/A1/sources/D1:p2', params={'reference_date': '2026-10-15'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), dict(
            citation_id='D1:p2', account_id='A1', document_id='D1', passage_number=2,
            title='Original note', source_date='2026-10-15', text='The account asked for training.',
        ))

    def test_citation_hides_wrong_owner_missing_and_later_sources(self):
        for path in (
            '/accounts/A2/sources/D1:p2', '/accounts/A1/sources/D1:p3', '/accounts/A1/sources/missing:p2',
            '/accounts/A1/sources/D1:p2?reference_date=2026-10-14',
        ):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 404)
                self.assertEqual(response.json(), {'outcome': 'failure', 'reason': 'passage_not_found'})

    def test_invalid_citations_are_rejected_before_querying(self):
        with patch('conduit.db.connection.psycopg.connect') as db:
            for citation in ('D1', 'D1:p0', 'D1:p02', 'D1:p2147483648', '%20:p2', 'D%001:p2', 'd' * 65 + ':p2'):
                with self.subTest(citation=citation):
                    response = self.client.get('/accounts/A1/sources/' + citation)
                    self.assertEqual(response.status_code, 422)
                    self.assertEqual(response.json(), {'outcome': 'rejected', 'reason': 'invalid_request'})
            db.assert_not_called()
