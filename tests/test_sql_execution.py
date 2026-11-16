from contextlib import nullcontext
from datetime import date
from decimal import Decimal
import os
from secrets import token_hex
import unittest
from unittest.mock import patch
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus

from conduit import sql_execution
from conduit.db import reader
from conduit.db.bootstrap import bootstrap
from conduit.db.connection import connect


class ReaderDatabase(unittest.TestCase):
    def setUp(self):
        admin = connect()
        admin.autocommit = True
        self.addCleanup(admin.close)
        database = 'conduit_test_' + uuid4().hex
        self.role = 'conduit_test_reader_' + uuid4().hex
        self.password = token_hex(24)
        self.addCleanup(admin.execute, sql.SQL('DROP ROLE IF EXISTS {}').format(sql.Identifier(self.role)))
        admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(database)))
        self.addCleanup(admin.execute, sql.SQL('DROP DATABASE {}').format(sql.Identifier(database)))
        self.db = psycopg.connect(dbname=database, connect_timeout=5)
        self.addCleanup(self.db.close)
        bootstrap(self.db)
        self.enterContext(patch.object(reader, 'READER_ROLE', self.role))
        self.enterContext(patch.dict(os.environ, PGDATABASE=database, CONDUIT_SQL_PASSWORD=self.password))


class ReaderProvisioningTests(ReaderDatabase):
    def test_direct_login_reads_only_approved_application_tables(self):
        reader.provision_reader(self.db, self.password)
        with patch.dict(os.environ, PGREQUIREAUTH='none'), reader.connect_reader() as connection:
            with connection.transaction():
                self.assertEqual(connection.execute('SELECT session_user, current_user').fetchone(),
                                 (self.role, self.role))
                attributes = connection.execute('''
                    SELECT rolcanlogin, rolinherit, rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls
                    FROM pg_catalog.pg_roles WHERE rolname = current_user
                ''').fetchone()
                self.assertEqual(attributes, (True, False, False, False, False, False, False))
                for table in ('accounts', 'contracts', 'support_tickets'):
                    self.assertEqual(connection.execute(f'SELECT count(*) FROM public.{table}').fetchone(), (0,))

            for query in (
                "INSERT INTO public.accounts VALUES ('A1', 'Northstar', NULL)",
                "UPDATE public.contracts SET annual_value_usd = 1",
                'DELETE FROM public.support_tickets',
                'SELECT title FROM public.documents',
                'SELECT text FROM public.document_passages',
                'SELECT embedding FROM public.passage_embeddings',
                'CREATE TEMP TABLE forbidden (id integer)',
            ):
                with self.subTest(query=query), self.assertRaises(psycopg.errors.InsufficientPrivilege):
                    with connection.transaction():
                        connection.execute('SET TRANSACTION READ WRITE')
                        connection.execute(query)

    def test_column_grant_drift_rolls_back_provisioning(self):
        with self.db.transaction():
            self.db.execute('GRANT SELECT (title) ON public.documents TO PUBLIC')

        with self.assertRaisesRegex(RuntimeError, 'privileges'):
            reader.provision_reader(self.db, self.password)

        with self.db.transaction():
            roles = self.db.execute('SELECT rolname FROM pg_roles WHERE rolname = %s', (self.role,)).fetchall()
            self.assertEqual(roles, [])
            self.assertTrue(self.db.execute("SELECT has_database_privilege('public', current_database(), 'TEMP')")
                            .fetchone()[0])
            self.db.execute('REVOKE SELECT (title) ON public.documents FROM PUBLIC')
        reader.provision_reader(self.db, self.password)

    def test_grants_on_project_data_in_another_schema_block_provisioning(self):
        with self.db.transaction():
            self.db.execute('CREATE SCHEMA internal')
            self.db.execute('ALTER TABLE public.documents SET SCHEMA internal')
            self.db.execute('GRANT USAGE ON SCHEMA internal TO PUBLIC')
            self.db.execute('GRANT SELECT (title) ON internal.documents TO PUBLIC')

        with self.assertRaisesRegex(RuntimeError, 'privileges'):
            reader.provision_reader(self.db, self.password)

    def test_repeat_provisioning_preserves_existing_credentials(self):
        reader.provision_reader(self.db, self.password)
        with self.assertRaisesRegex(RuntimeError, 'already exists'):
            reader.provision_reader(self.db, token_hex(24))
        with reader.connect_reader() as connection:
            self.assertEqual(connection.execute('SELECT session_user').fetchone(), (self.role,))


class SqlRejectionTests(unittest.TestCase):
    def test_rejected_sql_never_opens_a_database_connection(self):
        with patch('psycopg.connect', side_effect=AssertionError('Unexpected database connection')):
            for query, reason in (('SELECT FROM', 'invalid_sql'), ('DELETE FROM public.accounts', 'prohibited')):
                with self.subTest(query=query):
                    self.assertEqual(sql_execution.execute_sql(query), {'outcome': 'rejected', 'reason': reason})


class SqlExecutionTests(ReaderDatabase):
    def setUp(self):
        super().setUp()
        reader.provision_reader(self.db, self.password)
        with self.db.transaction():
            self.db.execute("""
                INSERT INTO public.accounts
                SELECT 'A' || lpad(n::text, 3, '0'), 'Northstar', NULL FROM generate_series(1, 101) AS n
            """)
            self.db.execute(
                "INSERT INTO public.contracts VALUES ('C1', 'A001', 123.40, '2026-01-01', '2027-01-01', NULL)"
            )

    def test_reader_credentials_fail_closed(self):
        for password in ('', 'wrong-reader-secret'):
            with self.subTest(missing=not password), patch.dict(os.environ, CONDUIT_SQL_PASSWORD=password):
                result = sql_execution.execute_sql('SELECT account_id FROM public.accounts')
                self.assertEqual((result['outcome'], result['reason']), ('failure', 'connection_failed'))
                self.assertNotIn('wrong-reader-secret', repr(result))

    def test_typed_and_empty_results_keep_column_metadata(self):
        query = """
            /* leading ; comment */
            SELECT a.account_id AS item, c.annual_value_usd AS item, c.start_date, c.renewal_date
            FROM "public"."accounts" AS a JOIN public.contracts AS c USING (account_id)
            WHERE a.account_id = '{}' ORDER BY a.account_id; -- trailing comment
        """
        columns = [
            {'name': 'item', 'type_oid': 25}, {'name': 'item', 'type_oid': 1700},
            {'name': 'start_date', 'type_oid': 1082}, {'name': 'renewal_date', 'type_oid': 1082},
        ]
        for account, rows in (('A001', [('A001', Decimal('123.40'), date(2026, 1, 1), None)]), ('A002', [])):
            with self.subTest(account=account):
                result = sql_execution.execute_sql(query.format(account))
                self.assertEqual(result['outcome'], 'success')
                self.assertEqual(result['columns'], columns)
                self.assertEqual(result['rows'], rows)
                self.assertFalse(result['truncated'])
                self.assertGreater(result['execution_seconds'], 0)

    def test_row_cap_distinguishes_complete_from_truncated(self):
        query = 'SELECT account_id FROM public.accounts ORDER BY account_id'
        expected_rows = [(f'A{number:03}',) for number in range(1, 101)]
        for candidate, truncated in ((query + ' LIMIT 100', False), (query, True)):
            with self.subTest(truncated=truncated):
                result = sql_execution.execute_sql(candidate)
                self.assertEqual(result['rows'], expected_rows)
                self.assertEqual(result['truncated'], truncated)

    def test_timeouts_roll_back_and_leave_reader_session_reusable(self):
        read = 'SELECT count(*) FROM public.accounts'
        expensive = 'SELECT count(*) FROM ' + ' CROSS JOIN '.join(f'public.accounts a{i}' for i in range(6))
        probe = """
            SELECT current_setting('transaction_read_only'), current_setting('search_path'),
                   current_setting('standard_conforming_strings'), current_setting('statement_timeout'),
                   current_setting('lock_timeout')
        """
        with reader.connect_reader() as connection:
            self.enterContext(patch.object(sql_execution, 'connect_reader', return_value=nullcontext(connection)))
            with connection.transaction():
                before = connection.execute(probe).fetchone()
            with patch.object(sql_execution, 'validate_sql', return_value='valid'):
                observed = sql_execution.execute_sql(probe)
            self.assertEqual(observed['rows'], [('on', 'pg_catalog, pg_temp', 'on', '2s', '1s')])

            for candidate, state, reason in ((read, '55P03', 'lock_unavailable'),
                                             (expensive, '57014', 'query_cancelled')):
                with self.subTest(state=state), self.db.transaction():
                    if state == '55P03':
                        self.db.execute('LOCK TABLE public.accounts IN ACCESS EXCLUSIVE MODE')
                    result = sql_execution.execute_sql(candidate)
                    self.assertEqual((result['outcome'], result['reason'], result['sqlstate']),
                                     ('failure', reason, state))
                    self.assertEqual(connection.info.transaction_status, TransactionStatus.IDLE)
                with connection.transaction():
                    self.assertEqual(connection.execute(probe).fetchone(), before)
                    self.assertEqual(connection.execute('SELECT name FROM pg_catalog.pg_cursors').fetchall(), [])
                self.assertEqual(sql_execution.execute_sql(read)['rows'], [(101,)])

    def test_scoped_aggregate_filters_every_base_scan(self):
        query = """
            WITH counts AS (SELECT count(*) AS total FROM public.accounts)
            SELECT total, (SELECT count(*) FROM public.contracts) FROM counts
        """
        result = sql_execution.execute_sql(query, result_scope={
            'kind': 'accounts', 'ids': ['A002', 'A003'], 'complete': True,
        })
        self.assertEqual(result['outcome'], 'success')
        self.assertEqual(result['rows'], [(2, 0)])
        self.assertNotEqual(result['sql'], query)

    def test_child_scope_cannot_read_an_unrelated_entity(self):
        with patch.object(sql_execution, 'connect_reader', side_effect=AssertionError('Unexpected connection')):
            result = sql_execution.execute_sql('SELECT count(*) FROM public.support_tickets', result_scope={
                'kind': 'contracts', 'ids': ['C1'], 'complete': True,
            })
        self.assertEqual((result['outcome'], result['reason']), ('rejected', 'unsupported_scope'))

    def test_chat_sql_repair_runs_with_the_same_scope_as_the_first_attempt(self):
        import json
        from pathlib import Path
        import tempfile

        from conduit import sql_workflow
        from conduit.sql_candidate import SqlCandidate

        candidates = [
            SqlCandidate(sql='SELECT missing_column FROM public.accounts', row_meaning='Accounts'),
            SqlCandidate(sql='SELECT count(*) FROM public.accounts', row_meaning='Account count'),
        ]

        def generate(prompt, model, record):
            record.start_attempt(prompt, {})
            return candidates.pop(0)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(sql_workflow, 'RUN_DIRECTORY', Path(directory)),
            patch.object(sql_workflow, 'generate_sql_candidate', side_effect=generate),
            patch.dict(os.environ, LANGSMITH_TRACING='false'),
        ):
            result = sql_workflow.run_sql(
                'Count those accounts', account_id='A002', context={
                    'previous_question': 'List accounts',
                    'result_scope': {'kind': 'accounts', 'ids': ['A001', 'A002'], 'complete': True},
                },
            )
            self.assertEqual(result['outcome'], 'answer')
            self.assertEqual(result['rows'], [(1,)])
            record = json.loads(Path(result['run_record_path']).read_text(encoding='utf-8'))
        first, second = record['attempts']
        self.assertEqual(first['sql_execution']['sqlstate'], '42703')
        for attempt in (first, second):
            request = json.loads(attempt['prompt'].split('ACTUAL REQUEST:\n', 1)[1])
            self.assertEqual(request['previous_question'], 'List accounts')
            self.assertEqual(request['result_scope']['ids'], ['A001', 'A002'])
