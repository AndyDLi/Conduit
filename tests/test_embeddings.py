import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from google.genai.types import ContentEmbedding, EmbedContentResponse
import psycopg
from psycopg import sql

from conduit import embeddings
from conduit.corpus.generate import COLUMNS, VERSIONS
from conduit.db.bootstrap import bootstrap
from conduit.db.connection import connect
from conduit.model import ProviderFailure
from conduit.seed.artifacts import write_dataset


def embedding_response(vector):
    return EmbedContentResponse(embeddings=[ContentEmbedding(values=vector)])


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
        self.vector = [1.0] + [0.0] * 1535
        self.second_vector = [0.0, 1.0] + [0.0] * 1534
        self.client = self.enterContext(patch.object(embeddings, 'create_embeddings')).return_value.__enter__.return_value
        self.embed = self.client.models.embed_content
        self.embed.side_effect = [embedding_response(self.vector), embedding_response(self.second_vector)]
        self.enterContext(patch.object(embeddings, 'sleep'))
        self.result = {}

    def index(self, **options):
        embeddings.index_passages(self.db, self.directory, self.result, **options)

    def count(self, table='public.passage_embeddings'):
        with self.db.transaction():
            return self.db.execute(sql.SQL('SELECT count(*) FROM {}').format(
                sql.Identifier(*table.split('.')),
            )).fetchone()[0]

    def test_interrupted_build_resumes_by_key_and_publishes_complete_index(self):
        self.embed.side_effect = [embedding_response(self.vector), ConnectionError('runtime disconnected')]
        with self.assertRaisesRegex(ProviderFailure, 'embedding_transport_failed'):
            self.index()
        self.assertEqual(self.count('conduit_embedding_work.passage_embeddings_staged'), 1)
        self.assertEqual(self.count(), 0)

        self.embed.reset_mock()
        self.embed.side_effect = [embedding_response(self.second_vector)]
        self.index()
        self.assertEqual(self.result['status'], 'ready')
        self.embed.assert_called_once()
        self.assertEqual(self.embed.call_args.kwargs['contents'], 'title: Review | text: The review is open.')
        self.assertEqual(self.embed.call_args.kwargs['config'].output_dimensionality, 1536)
        self.assertEqual(self.count(), 0)

        self.embed.reset_mock()
        self.index(publish=True)
        self.embed.assert_not_called()
        with self.db.transaction():
            rows = self.db.execute("""
                SELECT passage_number, embedding::text, model_tag, input_format, corpus_version
                FROM public.passage_embeddings ORDER BY passage_number
            """).fetchall()
        self.assertEqual(rows, [
            (1, '[1,' + '0,' * 1534 + '0]', 'gemini-embedding-2', 'qa-v1', 'corpus-v2'),
            (2, '[0,1,' + '0,' * 1533 + '0]', 'gemini-embedding-2', 'qa-v1', 'corpus-v2'),
        ])

    def test_mixed_or_incomplete_staging_cannot_publish(self):
        self.index(limit=1)
        with self.assertRaisesRegex(RuntimeError, 'incomplete'):
            self.index(publish=True)
        with self.db.transaction():
            self.db.execute("UPDATE conduit_embedding_work.passage_embeddings_staged SET input_format = 'wrong'")
        with self.assertRaisesRegex(RuntimeError, 'incompatible'):
            self.index()
        self.assertEqual(self.embed.call_count, 1)
        self.assertEqual(self.count(), 0)

    def test_source_edit_after_build_prevents_publication(self):
        self.index()
        with self.db.transaction():
            self.db.execute("UPDATE document_passages SET text = 'Changed.' WHERE passage_number = 1")
        with self.assertRaisesRegex(RuntimeError, 'differ'):
            self.index(publish=True)
        self.assertEqual(self.count(), 0)

    def test_malformed_embedding_does_not_commit_a_staging_row(self):
        for invalid in ([], [[1.0]], [[float('nan')] * 1536], [[0.0] * 1536], [self.vector, self.vector]):
            with self.subTest(vector_count=len(invalid)):
                self.embed.side_effect = None
                self.embed.return_value = EmbedContentResponse(
                    embeddings=[ContentEmbedding(values=vector) for vector in invalid],
                )
                with self.assertRaisesRegex(RuntimeError, 'vector'):
                    self.index()
                self.assertEqual(self.count('conduit_embedding_work.passage_embeddings_staged'), 0)
                self.assertEqual(self.count(), 0)

    def test_old_index_survives_publication_and_can_be_restored(self):
        with self.db.transaction():
            self.db.execute('DROP TABLE public.passage_embeddings')
            self.db.execute("""
                CREATE TABLE public.passage_embeddings (
                    document_id text NOT NULL, passage_number integer NOT NULL,
                    embedding public.vector(384) NOT NULL CHECK (public.vector_norm(embedding) > 0),
                    model_tag text NOT NULL, model_digest text NOT NULL, corpus_version text NOT NULL,
                    PRIMARY KEY (document_id, passage_number),
                    FOREIGN KEY (document_id, passage_number)
                        REFERENCES public.document_passages (document_id, passage_number)
                )
            """)
            self.db.execute("""
                INSERT INTO public.passage_embeddings VALUES
                  ('D1', 1, %s::vector, 'all-minilm:l6-v2', 'old-digest', 'corpus-v2')
            """,
                            (json.dumps([1.0] + [0.0] * 383),))
        self.index()
        with self.assertRaisesRegex(RuntimeError, 'rollback'):
            self.index(publish=True)
        with self.db.transaction():
            self.db.execute("""
                INSERT INTO public.passage_embeddings VALUES
                  ('D1', 2, %s::vector, 'all-minilm:l6-v2', 'old-digest', 'corpus-v2')
            """, (json.dumps([1.0] + [0.0] * 383),))
        self.index(publish=True)
        self.assertEqual(self.count(), 2)
        with self.db.transaction():
            self.db.execute('ALTER TABLE public.passage_embeddings RENAME TO passage_embeddings_staged')
            self.db.execute('ALTER TABLE public.passage_embeddings_staged SET SCHEMA conduit_embedding_work')
            self.db.execute('ALTER TABLE conduit_embedding_work.passage_embeddings SET SCHEMA public')
            row = self.db.execute(
                'SELECT public.vector_dims(embedding), model_digest FROM public.passage_embeddings',
            ).fetchone()
        self.assertEqual(row, (384, 'old-digest'))
        self.assertEqual(self.count('conduit_embedding_work.passage_embeddings_staged'), 2)
