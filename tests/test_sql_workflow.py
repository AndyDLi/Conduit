from datetime import date
from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from psycopg.errors import QueryCanceled, UndefinedColumn

from conduit import sql_execution


READ = 'SELECT annual_value_usd, end_date, renewal_date FROM public.contracts'
BAD_COLUMN = 'SELECT missing_column FROM public.contracts'
ROW_MEANING = 'One row per contract'


class SqlWorkflowTests(unittest.TestCase):
    def setUp(self):
        from conduit import sql_workflow

        self.workflow = sql_workflow
        self.enterContext(patch.dict(os.environ, LANGSMITH_TRACING='false', LANGSMITH_API_KEY=''))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('Unexpected network access.')))
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(sql_workflow, 'RUN_DIRECTORY', Path(directory), create=True))
        self.invoke = self.enterContext(patch.object(ChatOllama, 'invoke', autospec=True))
        self.connect = self.enterContext(patch.object(sql_execution, 'connect_reader'))
        self.read = self.enterContext(patch.object(sql_execution, '_read_query'))

        self.columns = [
            {'name': 'annual_value_usd', 'type_oid': 1700},
            {'name': 'end_date', 'type_oid': 1082},
            {'name': 'renewal_date', 'type_oid': 1082},
        ]
        self.rows = [(Decimal('1500.00'), date(2027, 2, 3), None)]
        self.read.return_value = {
            'outcome': 'success', 'columns': self.columns, 'rows': self.rows, 'truncated': False,
        }

    def completion(self, fields, done_reason='stop'):
        return AIMessage(
            content=json.dumps(fields),
            response_metadata={'done': True, 'done_reason': done_reason},
            usage_metadata={'input_tokens': 850, 'output_tokens': 50, 'total_tokens': 900},
        )

    def candidate(self, sql, done_reason='stop'):
        return self.completion({'sql': sql, 'row_meaning': ROW_MEANING}, done_reason)

    def test_first_candidate_returns_typed_rows_from_the_executor(self):
        self.invoke.return_value = self.candidate(READ)

        result = self.workflow.run_sql('List contract values and dates.', reference_date='2026-11-01')

        self.assertEqual(result['workflow'], 'sql')
        self.assertEqual(result['outcome'], 'answer')
        self.assertEqual(result['sql'], READ)
        self.assertEqual(result['row_meaning'], ROW_MEANING)
        self.assertEqual(result['reference_date'], '2026-11-01')
        self.assertEqual(result['columns'], self.columns)
        self.assertEqual(result['rows'], self.rows)
        self.assertIsInstance(result['rows'][0][0], Decimal)
        self.assertIsInstance(result['rows'][0][1], date)
        self.assertFalse(result['truncated'])
        self.invoke.assert_called_once()
        self.connect.assert_called_once_with()
        self.assertEqual(self.read.call_args.args[1], READ)

    def test_prohibited_and_invalid_sql_stop_before_connecting(self):
        for sql, reason in (
            ('DELETE FROM public.support_tickets', 'prohibited'),
            ('SELECT * FROM public.documents', 'prohibited'),
            ('SELECT FROM', 'invalid_sql'),
        ):
            with self.subTest(reason=reason, sql=sql):
                self.invoke.reset_mock()
                self.invoke.return_value = self.candidate(sql)

                result = self.workflow.run_sql('Show support ticket information.')

                self.assertEqual((result['outcome'], result['reason']), ('rejected', reason))
                self.invoke.assert_called_once()
                self.connect.assert_not_called()

    def test_clarification_and_incomplete_output_never_reach_the_reader(self):
        clarification = 'Do you mean an individual contract or total account value?'
        for response, outcome in (
            (self.completion({'clarification': clarification}), 'clarification'),
            (self.candidate(READ, done_reason='length'), 'failure'),
        ):
            with self.subTest(outcome=outcome):
                self.invoke.reset_mock()
                self.invoke.return_value = response

                result = self.workflow.run_sql('Which accounts have annual contracts over $50,000?')

                self.assertEqual(result['outcome'], outcome)
                if outcome == 'clarification':
                    self.assertEqual(result['clarification'], clarification)
                else:
                    self.assertEqual(result['reason'], 'invalid_model_response')
                self.invoke.assert_called_once()
                self.connect.assert_not_called()

    def test_invalid_request_and_oversized_prompt_skip_generation(self):
        for inputs, reason in (
            ({'question': ' '}, 'invalid_input'),
            ({'question': 'List contracts.', 'account_id': ''}, 'invalid_input'),
            ({'question': 'List contracts.', 'reference_date': '2026-02-30'}, 'invalid_input'),
            ({'question': 'é' * 2000}, 'prompt_too_long'),
        ):
            with self.subTest(reason=reason):
                result = self.workflow.run_sql(**inputs)

                self.assertEqual((result['outcome'], result['reason']), ('rejected', reason))
                self.invoke.assert_not_called()
                self.connect.assert_not_called()

    def test_noneligible_database_failure_ends_after_one_generation(self):
        self.invoke.return_value = self.candidate(READ)
        self.read.side_effect = QueryCanceled('private server detail')

        result = self.workflow.run_sql('List contract values and dates.')

        self.assertEqual((result['outcome'], result['reason']), ('failure', 'query_cancelled'))
        self.assertEqual(result['sqlstate'], '57014')
        self.assertNotIn('private server detail', str(result))
        self.invoke.assert_called_once()
        self.connect.assert_called_once_with()

    def test_one_eligible_read_error_can_be_repaired(self):
        self.invoke.side_effect = [self.candidate(BAD_COLUMN), self.candidate(READ)]
        self.read.side_effect = [UndefinedColumn('private server detail'), self.read.return_value]

        result = self.workflow.run_sql('List contract values and dates.')

        self.assertEqual(result['outcome'], 'answer')
        self.assertEqual(result['sql'], READ)
        self.assertEqual(result['rows'], self.rows)
        self.assertEqual(self.invoke.call_count, 2)
        self.assertEqual([call.args[1] for call in self.read.call_args_list], [BAD_COLUMN, READ])

    def test_two_eligible_read_errors_end_in_failure(self):
        revised = 'SELECT another_missing_column FROM public.contracts'
        self.invoke.side_effect = [self.candidate(BAD_COLUMN), self.candidate(revised)]
        self.read.side_effect = [UndefinedColumn('first failure'), UndefinedColumn('second failure')]

        result = self.workflow.run_sql('List contract values and dates.')

        self.assertEqual((result['outcome'], result['reason']), ('failure', 'repair_exhausted'))
        self.assertEqual(result['sqlstate'], '42703')
        self.assertNotIn('rows', result)
        self.assertEqual(self.invoke.call_count, 2)
        self.assertEqual([call.args[1] for call in self.read.call_args_list], [BAD_COLUMN, revised])
