from datetime import date
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import psycopg
from psycopg import sql

from conduit import embeddings
from conduit.corpus.generate import COLUMNS, VERSIONS
from conduit.db.bootstrap import bootstrap
from conduit.db.connection import connect
from conduit.seed.artifacts import write_dataset


class IndexingTests(unittest.TestCase):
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
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'documents'
        write_dataset(self.directory, {
            'documents': [dict(document_id='D1', account_id='A1', title='Review',
                               document_type='account_note', source_date='2026-01-01')],
            'document_passages': [dict(document_id='D1', passage_number=2, text='The review is open.'),
                                  dict(document_id='D1', passage_number=1, text='An action is due.')],
        }, columns=COLUMNS, versions=VERSIONS)
        with self.db.transaction():
            self.db.execute("INSERT INTO accounts VALUES ('A1', 'Northstar', NULL)")
            self.db.execute("INSERT INTO documents VALUES ('D1', 'A1', 'Review', 'account_note', '2026-01-01')")
            self.db.execute("""INSERT INTO document_passages VALUES ('D1', 1, 'An action is due.'),
                                                                  ('D1', 2, 'The review is open.')""")
        self.vector = [1.0] + [0.0] * 383
        self.second_vector = [0.0, 1.0] + [0.0] * 382
        self.model = Mock()
        self.model.embed_documents.return_value = [self.vector, self.second_vector]
        self.enterContext(patch.object(embeddings, 'create_embeddings', return_value=self.model))
        self.digest = self.enterContext(patch.object(embeddings, 'get_model_digest', return_value='model-digest'))
        self.result = {}

    def index(self):
        embeddings.index_passages(self.db, self.directory, self.result)

    def stored_count(self):
        with self.db.transaction():
            return self.db.execute('SELECT count(*) FROM public.passage_embeddings').fetchone()[0]

    def test_whole_passages_keep_their_vectors_and_source_identity_on_repeat(self):
        self.index()
        self.assertEqual(self.result['status'], 'indexed')
        self.model.embed_documents.assert_called_once_with(['An action is due.', 'The review is open.'])
        with self.db.transaction():
            actual = self.db.execute('''
                SELECT d.account_id, d.source_date, p.document_id || ':p' || p.passage_number,
                       p.text, e.embedding::text, e.model_tag, e.model_digest, e.corpus_version
                FROM public.passage_embeddings e JOIN public.document_passages p USING (document_id, passage_number)
                JOIN public.documents d USING (document_id) ORDER BY p.passage_number
            ''').fetchall()
        self.assertEqual(actual, [
            ('A1', date(2026, 1, 1), 'D1:p1', 'An action is due.',
             '[1,' + '0,' * 382 + '0]', 'all-minilm:l6-v2', 'model-digest', 'corpus-v2'),
            ('A1', date(2026, 1, 1), 'D1:p2', 'The review is open.',
             '[0,1,' + '0,' * 381 + '0]', 'all-minilm:l6-v2', 'model-digest', 'corpus-v2'),
        ])
        self.model.embed_documents.reset_mock()
        self.index()
        self.assertEqual((self.result['status'], self.result['batch_attempts']), ('unchanged', 0))
        self.model.embed_documents.assert_not_called()
        self.assertEqual(self.stored_count(), 2)

    def test_partial_or_different_model_storage_refuses_to_embed(self):
        with self.db.transaction():
            self.db.execute("INSERT INTO passage_embeddings VALUES ('D1', 1, %s::vector, %s, %s, 'corpus-v2')",
                            (json.dumps(self.vector), 'all-minilm:l6-v2', 'model-digest'))
        with self.assertRaisesRegex(RuntimeError, 'partial'):
            self.index()
        with self.db.transaction():
            self.db.execute("INSERT INTO passage_embeddings VALUES ('D1', 2, %s::vector, %s, %s, 'corpus-v2')",
                            (json.dumps(self.vector), 'all-minilm:l6-v2', 'other-digest'))
        with self.assertRaisesRegex(RuntimeError, 'incompatible'):
            self.index()
        self.model.embed_documents.assert_not_called()
        self.assertEqual(self.stored_count(), 2)

    def test_source_edit_during_embedding_prevents_publication(self):
        def embed(_texts):
            with self.db.transaction():
                self.db.execute("UPDATE document_passages SET text = 'Changed.' WHERE passage_number = 1")
            return [self.vector, self.second_vector]

        self.model.embed_documents.side_effect = embed
        with self.assertRaisesRegex(RuntimeError, 'differ'):
            self.index()
        self.assertEqual(self.stored_count(), 0)

    def test_malformed_batch_leaves_no_vectors(self):
        for invalid in ([self.vector], [[1.0], self.vector], [[float('nan')] * 384, self.vector],
                        [[0.0] * 384, self.vector]):
            with self.subTest(invalid=invalid[0][:3]):
                self.model.embed_documents.return_value = invalid
                with self.assertRaisesRegex(RuntimeError, 'vector'):
                    self.index()
                self.assertEqual(self.stored_count(), 0)

    def test_failure_after_first_batch_reports_progress_without_publishing(self):
        self.model.embed_documents.side_effect = [[self.vector], ConnectionError('runtime disconnected')]
        with patch.object(embeddings, 'BATCH_SIZE', 1), self.assertRaises(ConnectionError):
            self.index()
        self.assertEqual(self.result['batch_attempts'], 2)
        self.assertEqual(self.result['embedded_passages'], 1)
        self.assertEqual(self.result['committed_vectors'], 0)
        self.assertEqual(self.stored_count(), 0)

    def test_failed_insert_rolls_back_other_valid_rows(self):
        with self.db.transaction():
            self.db.execute('ALTER TABLE passage_embeddings ADD CHECK (passage_number = 1)')
        with self.assertRaises(psycopg.errors.CheckViolation):
            self.index()
        self.assertEqual(self.result['committed_vectors'], 0)
        self.assertEqual(self.stored_count(), 0)
