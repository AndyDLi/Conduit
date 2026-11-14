import os
from pathlib import Path
import socket
import tempfile
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

import psycopg
from psycopg import sql

from conduit.db import bootstrap as module
from conduit.db.connection import connect


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        admin = connect()
        admin.autocommit = True
        self.addCleanup(admin.close)
        name = 'conduit_test_' + uuid4().hex
        admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        self.addCleanup(admin.execute, sql.SQL('DROP DATABASE {}').format(sql.Identifier(name)))
        self.db = psycopg.connect(dbname=name, connect_timeout=5)
        self.addCleanup(self.db.close)

    def test_embedding_column_supports_hosted_vectors(self):
        module.bootstrap(self.db)
        with self.db.transaction():
            dimensions = self.db.execute("""
                SELECT atttypmod FROM pg_attribute
                WHERE attrelid = 'public.passage_embeddings'::regclass AND attname = 'embedding'
            """).fetchone()[0]
        self.assertEqual(dimensions, 1536)

    def test_fresh_schema_and_nullable_records(self):
        result = module.bootstrap(self.db)
        self.assertTrue(result['pgvector'])
        self.assertTrue(result['postgresql'])
        with self.db.transaction():
            tables = self.db.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'").fetchall()
            self.assertEqual({r[0] for r in tables}, {
                'accounts', 'contracts', 'support_tickets', 'documents', 'document_passages', 'passage_embeddings',
            })
            self.db.execute("INSERT INTO accounts VALUES ('A1', 'Northstar', NULL)")
            self.db.execute("INSERT INTO contracts VALUES ('C1', 'A1', 0, '2026-01-01', '2027-01-01', NULL)")
            self.db.execute("INSERT INTO support_tickets VALUES ('T1', 'A1', 'Help', '2026-01-01', NULL)")
            self.db.execute("INSERT INTO documents VALUES ('D1', 'A1', 'Review', 'account_note', '2026-01-01')")
            self.db.execute("INSERT INTO document_passages VALUES ('D1', 1, 'An action.')")

    def test_repeat_keeps_existing_data(self):
        first = module.bootstrap(self.db)
        with self.db.transaction():
            self.db.execute("INSERT INTO accounts VALUES ('A1', 'Northstar', NULL)")
        self.assertEqual(module.bootstrap(self.db), first)
        with self.db.transaction():
            self.assertEqual(self.db.execute('SELECT name FROM accounts').fetchall(), [('Northstar',)])

    def test_populated_base_schema_gains_embedding_storage(self):
        with self.db.transaction():
            self.db.execute(module.SCHEMA_FILE.read_text(encoding='utf-8'), prepare=False)
            self.db.execute("INSERT INTO accounts VALUES ('A1', 'Northstar', NULL)")
            self.db.execute("INSERT INTO documents VALUES ('D1', 'A1', 'Review', 'account_note', '2026-01-01')")
            self.db.execute("INSERT INTO document_passages VALUES ('D1', 1, 'An action.')")
        module.bootstrap(self.db)
        with self.db.transaction():
            self.assertEqual(self.db.execute('SELECT text FROM document_passages').fetchone(), ('An action.',))
            self.assertEqual(self.db.execute('SELECT count(*) FROM passage_embeddings').fetchone(), (0,))

    def test_constraints_reject_invalid_records(self):
        module.bootstrap(self.db)
        with self.db.transaction():
            self.db.execute("INSERT INTO accounts VALUES ('A1', 'Northstar', NULL)")
            self.db.execute("INSERT INTO documents VALUES ('D1', 'A1', 'Note', 'account_note', '2026-01-01')")
            self.db.execute("INSERT INTO document_passages VALUES ('D1', 1, 'Paragraph')")
        cases = [
            ("INSERT INTO contracts VALUES ('C1', 'missing', 10, '2026-01-01', '2027-01-01', NULL)",
             psycopg.errors.ForeignKeyViolation),
            ("INSERT INTO contracts VALUES ('C1', 'A1', -1, '2026-01-01', '2027-01-01', NULL)",
             psycopg.errors.CheckViolation),
            ("INSERT INTO contracts VALUES ('C1', 'A1', 1, '2027-01-01', '2026-01-01', NULL)",
             psycopg.errors.CheckViolation),
            ("INSERT INTO support_tickets VALUES ('T1', 'A1', 'Help', '2026-02-01', '2026-01-01')",
             psycopg.errors.CheckViolation),
            ("INSERT INTO document_passages VALUES ('D1', 0, 'Paragraph')", psycopg.errors.CheckViolation),
            ("INSERT INTO document_passages VALUES ('D1', 1, 'Duplicate')", psycopg.errors.UniqueViolation),
        ]
        for query, error in cases:
            with self.subTest(query=query), self.assertRaises(error), self.db.transaction():
                self.db.execute(query)

    def test_rejects_unrecognized_existing_objects(self):
        with self.db.transaction():
            self.db.execute('CREATE TABLE unrelated (id integer)')
        with self.assertRaisesRegex(RuntimeError, 'existing|schema'):
            module.bootstrap(self.db)
        with self.db.transaction():
            self.assertIsNotNone(self.db.execute("SELECT to_regclass('unrelated')").fetchone()[0])
            self.assertIsNone(self.db.execute("SELECT to_regclass('accounts')").fetchone()[0])

    def test_setup_failure_rolls_back_everything(self):
        with tempfile.TemporaryDirectory() as directory:
            broken = Path(directory) / 'schema.sql'
            broken.write_text(module.SCHEMA_FILE.read_text() + '\nSELECT 1 / 0;\n')
            with patch.object(module, 'SCHEMA_FILE', broken):
                with self.assertRaises(psycopg.errors.DivisionByZero):
                    module.bootstrap(self.db)
        with self.db.transaction():
            self.assertIsNone(self.db.execute("SELECT to_regclass('accounts')").fetchone()[0])
            self.assertIsNone(self.db.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'").fetchone())
        module.bootstrap(self.db)


    def test_sql_comment_change_does_not_block_repeat_setup(self):
        module.bootstrap(self.db)
        with self.db.transaction():
            self.db.execute("INSERT INTO accounts VALUES ('A1', 'Keep me', NULL)")
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / 'schema.sql'
            changed.write_text(module.SCHEMA_FILE.read_text() + '\n-- harmless comment\n')
            with patch.object(module, 'SCHEMA_FILE', changed):
                module.bootstrap(self.db)
        with self.db.transaction():
            self.assertEqual(self.db.execute('SELECT name FROM accounts').fetchall(), [('Keep me',)])


class ConnectionTests(unittest.TestCase):
    def test_connection_failure_is_bounded_and_hides_credentials(self):
        with socket.socket() as reserved:
            reserved.bind(('127.0.0.1', 0))
            settings = {'PGHOST': '127.0.0.1', 'PGPORT': str(reserved.getsockname()[1]),
                        'PGPASSWORD': 'secret-must-not-appear'}
            started = time.monotonic()
            with patch.dict(os.environ, settings), self.assertRaises(RuntimeError) as error:
                connect()
            self.assertLess(time.monotonic() - started, 8)
            self.assertNotIn(settings['PGPASSWORD'], str(error.exception))
            self.assertIn('connection', str(error.exception).lower())
