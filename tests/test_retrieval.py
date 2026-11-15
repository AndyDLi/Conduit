import json
import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx
from google.genai.errors import ClientError
from google.genai.types import ContentEmbedding, EmbedContentResponse
import psycopg
from psycopg import sql

from conduit import retrieval
from conduit.db.bootstrap import bootstrap
from conduit.db.connection import connect


QUERY = 'What did the account report?'
MATCH = [1.0] + [0.0] * 1535


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        admin = connect()
        admin.autocommit = True
        self.addCleanup(admin.close)
        name = 'conduit_test_' + uuid4().hex
        database = sql.Identifier(name)
        admin.execute(sql.SQL('CREATE DATABASE {}').format(database))
        self.addCleanup(admin.execute, sql.SQL('DROP DATABASE {}').format(database))
        self.db = psycopg.connect(dbname=name, connect_timeout=5, autocommit=True)
        self.addCleanup(self.db.close)
        bootstrap(self.db)
        self.enterContext(patch.object(retrieval, 'connect', side_effect=lambda: psycopg.connect(dbname=name)))
        client = self.enterContext(patch.object(retrieval, 'create_embeddings')).return_value.__enter__.return_value
        self.embed = client.models.embed_content
        self.embed.return_value = EmbedContentResponse(embeddings=[ContentEmbedding(values=MATCH)])

        with self.db.transaction():
            self.db.execute("INSERT INTO accounts VALUES ('A1', 'Delta Air Lines', NULL),"
                            " ('A2', 'Delta Electronics', NULL), ('A3', 'No Documents', NULL)")
            self.db.execute("""
                INSERT INTO documents VALUES
                    ('D1', 'A1', 'Latest note', 'account_note', '2026-10-20'),
                    ('D2', 'A1', 'Older meeting', 'meeting_summary', '2026-10-15'),
                    ('D3', 'A1', 'Future note', 'account_note', '2026-10-21'),
                    ('D4', 'A2', 'Different Delta', 'account_note', '2026-10-19')
            """)
            self.add_passage('D1', 1, 'The reporting issue is still open.', [1.0, 1.0] + [0.0] * 1534)
            self.add_passage('D1', 2, 'The team ordered lunch.', [0.0, 1.0] + [0.0] * 1534)
            self.add_passage('D1', 3, 'The customer asked about reporting.', [1.0, -1.0] + [0.0] * 1534)
            self.add_passage('D2', 1, 'The reporting issue was marked resolved.', MATCH)
            self.add_passage('D3', 1, 'Future reporting update.', MATCH)
            self.add_passage('D4', 1, 'The other Delta reported a problem.', MATCH)

    def add_passage(self, document_id, number, text, vector):
        self.db.execute('INSERT INTO document_passages VALUES (%s, %s, %s)', (document_id, number, text))
        self.db.execute("""
            INSERT INTO passage_embeddings VALUES (%s, %s, %s::vector, 'gemini-embedding-2', 'qa-v1', 'test-snapshot', 'corpus-v2')
        """, (document_id, number, json.dumps(vector)))

    def test_account_scope_excludes_better_matches_and_ranks_original_passages(self):
        result = retrieval.retrieve_evidence(QUERY, account_id='A1')
        self.assertEqual(result['outcome'], 'retrieved')
        self.assertEqual(result['reference_date'], '2026-10-20')
        passages = result['passages']
        self.assertEqual([p['citation_id'] for p in passages], ['D2:p1', 'D1:p1', 'D1:p3', 'D1:p2'])
        self.assertEqual([p['account_id'] for p in passages], ['A1'] * 4)
        self.assertEqual(passages[0]['distance'], 0.0)
        self.assertEqual(passages[1]['distance'], passages[2]['distance'])
        self.assertLess(passages[2]['distance'], passages[3]['distance'])
        for passage in passages:
            source = self.db.execute("""
                SELECT d.title, d.source_date, p.text FROM document_passages AS p
                JOIN documents AS d USING (document_id)
                WHERE p.document_id = %s AND p.passage_number = %s
            """, (passage['document_id'], passage['passage_number'])).fetchone()
            self.assertEqual((passage['title'], passage['source_date'], passage['text']),
                             (source[0], source[1].isoformat(), source[2]))
        self.embed.assert_called_once()
        self.assertEqual(self.embed.call_args.kwargs['contents'], 'task: question answering | query: ' + QUERY)
        self.assertEqual(self.embed.call_args.kwargs['config'].output_dimensionality, 1536)

    def test_selected_document_supplies_owner_and_excludes_better_account_match(self):
        result = retrieval.retrieve_evidence(QUERY, document_id='D1')
        self.assertEqual((result['outcome'], result['account_id'], result['document_id']), ('retrieved', 'A1', 'D1'))
        self.assertEqual([p['citation_id'] for p in result['passages']], ['D1:p1', 'D1:p3', 'D1:p2'])

    def test_no_eligible_scope_stops_before_embedding(self):
        for selections, outcome, reason in (
            ({}, 'clarification', 'select_account'),
            ({'account_id': 'missing'}, 'clarification', 'account_not_found'),
            ({'account_id': 'A2', 'document_id': 'D1'}, 'clarification', 'account_document_conflict'),
            ({'account_id': 'A1', 'document_id': 'missing'}, 'insufficient_evidence', 'document_not_available'),
            ({'account_id': 'A1', 'document_id': 'D3'}, 'insufficient_evidence', 'document_not_available'),
            ({'account_id': 'A3'}, 'insufficient_evidence', 'no_eligible_passages'),
            ({'account_id': 'A1', 'reference_date': '2026-10-14'}, 'insufficient_evidence', 'no_eligible_passages'),
        ):
            with self.subTest(selections=selections):
                result = retrieval.retrieve_evidence(QUERY, **selections)
                self.assertEqual((result['outcome'], result['reason'], result['passages']), (outcome, reason, []))
        self.embed.assert_not_called()

    def test_invalid_request_is_rejected_before_scope_lookup(self):
        with patch.object(retrieval, 'connect') as connect_db:
            for question, selections in (
                (' ', {'account_id': 'A1'}),
                ('x' * 2001, {'account_id': 'A1'}),
                (QUERY, {'account_id': 'A1', 'document_id': ' '}),
                (QUERY, {'account_id': 'A1\x00'}),
                (QUERY, {'account_id': 'x' * 65}),
                (QUERY, {'account_id': 'A1', 'reference_date': '20261020'}),
            ):
                with self.subTest(question=question[:10], selections=selections):
                    result = retrieval.retrieve_evidence(question, **selections)
                    self.assertEqual((result['outcome'], result['reason']), ('rejected', 'invalid_input'))
            connect_db.assert_not_called()

    def test_ranked_result_stops_at_twelve(self):
        with self.db.transaction():
            for number in range(4, 16):
                self.add_passage('D1', number, f'Extra passage {number}.', MATCH)
        result = retrieval.retrieve_evidence(QUERY, document_id='D1')
        self.assertEqual([p['passage_number'] for p in result['passages']], list(range(4, 16)))

    def test_missing_or_incompatible_vector_fails_without_partial_passages(self):
        self.db.execute("UPDATE passage_embeddings SET input_format = 'stale' WHERE document_id = 'D2'")
        result = retrieval.retrieve_evidence(QUERY, account_id='A1')
        self.assertEqual((result['outcome'], result['reason'], result['passages']),
                         ('failure', 'index_incomplete_or_incompatible', []))
        selected = retrieval.retrieve_evidence(QUERY, document_id='D1')
        self.assertEqual(selected['outcome'], 'retrieved')
        self.db.execute("DELETE FROM passage_embeddings WHERE document_id = 'D2'")
        result = retrieval.retrieve_evidence(QUERY, account_id='A1')
        self.assertEqual((result['outcome'], result['reason'], result['passages']),
                         ('failure', 'index_incomplete_or_incompatible', []))

    def test_mixed_source_snapshots_cannot_be_ranked(self):
        self.db.execute("UPDATE passage_embeddings SET source_snapshot = 'another' WHERE document_id = 'D2'")
        result = retrieval.retrieve_evidence(QUERY, account_id='A1')
        self.assertEqual((result['outcome'], result['reason'], result['passages']),
                         ('failure', 'index_incomplete_or_incompatible', []))

    def test_embedding_quota_surfaces_retry_delay(self):
        response = httpx.Response(429, headers={'Retry-After': '20'})
        self.embed.side_effect = ClientError(429, {'error': {'code': 429}}, response)
        result = retrieval.retrieve_evidence(QUERY, account_id='A1')
        self.assertEqual((result['outcome'], result['reason'], result['passages']),
                         ('failure', 'embedding_rate_limited', []))
        self.assertEqual(result['retry_after'], 20)
        self.embed.assert_called_once()

    def test_invalid_vectors_fail_before_ranking(self):
        for vectors in ([], [MATCH, MATCH], [[1.0]], [[0.0] * 1536], [[float('nan')] + MATCH[1:]]):
            with self.subTest(vector_count=len(vectors), first=repr(vectors)[:24]):
                self.embed.return_value = EmbedContentResponse(embeddings=[ContentEmbedding(values=v) for v in vectors])
                result = retrieval.retrieve_evidence(QUERY, account_id='A1')
                self.assertEqual((result['outcome'], result['reason'], result['passages']),
                                 ('failure', 'invalid_query_embedding', []))

    def test_service_failures_are_distinct_from_empty_evidence(self):
        self.embed.side_effect = ConnectionError('Provider disconnected')
        result = retrieval.retrieve_evidence(QUERY, account_id='A1')
        self.assertEqual((result['outcome'], result['reason'], result['passages']),
                         ('failure', 'embedding_transport_failed', []))
        with patch.object(retrieval, 'connect', side_effect=RuntimeError('Database unavailable')):
            result = retrieval.retrieve_evidence(QUERY, account_id='A1')
        self.assertEqual((result['outcome'], result['reason'], result['passages']), ('failure', 'database_failed', []))
