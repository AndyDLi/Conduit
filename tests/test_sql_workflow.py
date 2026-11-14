from datetime import date
from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import UUID

import httpx
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import Client as TraceClient
from psycopg.errors import GroupingError, QueryCanceled, UndefinedColumn

from conduit import sql_execution
from conduit.run_record import RunRecord
from test_model import gemini_model, gemini_response


READ = 'SELECT annual_value_usd, end_date, renewal_date FROM public.contracts'
BAD_COLUMN = 'SELECT missing_column FROM public.contracts'
ROW_MEANING = 'One row per contract'
INVOKE_MODEL = ChatGoogleGenerativeAI.invoke


class SqlWorkflowTests(unittest.TestCase):
    def setUp(self):
        from conduit import sql_workflow

        self.workflow = sql_workflow
        self.enterContext(patch.dict(os.environ, LANGSMITH_TRACING='false', LANGSMITH_API_KEY='', GEMINI_API_KEY='test-gemini-key'))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('Unexpected network access.')))
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(sql_workflow, 'RUN_DIRECTORY', Path(directory)))
        self.invoke = self.enterContext(patch.object(ChatGoogleGenerativeAI, 'invoke', autospec=True))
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
            response_metadata={'finish_reason': {'stop': 'STOP', 'length': 'MAX_TOKENS'}[done_reason]},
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
        record = self.saved(result)
        self.assertEqual(record['request_id'], result['request_id'])
        self.assertEqual(record['result']['rows'], [['1500.00', '2027-02-03', None]])
        self.assertEqual(record['attempts'][0]['usage_metadata']['total_tokens'], 900)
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
                self.connect.reset_mock()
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
                self.connect.reset_mock()
                self.invoke.return_value = response

                result = self.workflow.run_sql('Which accounts have annual contracts over $50,000?')

                self.assertEqual(result['outcome'], outcome)
                if outcome == 'clarification':
                    self.assertEqual(result['clarification'], clarification)
                else:
                    self.assertEqual(result['reason'], 'invalid_model_response')
                    record = self.saved(result)
                    self.assertEqual(record['outcome'], 'failure')
                    self.assertEqual(record['error'], 'InvalidModelResponse')
                    self.assertEqual(record['attempts'][0]['error'], 'InvalidModelResponse')
                self.invoke.assert_called_once()
                self.connect.assert_not_called()

    def test_value_basis_statements_and_unpunctuated_questions_are_normalized(self):
        recorded_reply = (
            "The query asks for 'customers' with contracts above $50,000. In this schema, the atomic unit of "
            "value is the contract (annual_value_usd). The threshold likely applies to individual contracts "
            "rather than account totals unless specified otherwise. Additionally, 'active' status is implied "
            "by the reference date context in previous examples, but the prompt does not explicitly state "
            "'active'. I will assume active contracts (start_date <= ref_date < end_date) are required for "
            "this specific request to match the pattern of 'current-customer renewals' logic seen in other "
            "examples, as inactive contracts would likely not be considered for a customer's standing at a "
            "specific date. If the user meant all-time contracts, they should specify 'all time'. I will "
            "proceed with active contracts as per standard business intelligence practices for 'customer "
            "status' queries unless 'all time' is explicitly requested."
        )
        fixed_question = (
            "Should the threshold apply to each individual contract or to the account's "
            "total active annual contract value?"
        )
        scope_question = 'Which account should I use?'
        value_question = 'Should the threshold apply to individual contracts or account totals?'
        unpunctuated = 'Do you want the threshold to apply to individual contract value or account totals'
        identifier = 'The threshold applies to account totals. I still need the individual contract ID.'
        account_basis = (
            "The threshold may apply to each individual contract or the account's total active annual contract value."
        )
        instruction = 'Please specify whether the threshold applies to individual contract value or account totals.'
        one_basis = 'The threshold applies to individual contracts. Please specify the account.'
        for reply, expected in (
            (recorded_reply, fixed_question),
            (scope_question, scope_question),
            (value_question, value_question),
            (one_basis, one_basis),
            (unpunctuated, unpunctuated + '?'),
            ('Which account should I use.', scope_question),
            (instruction, instruction),
            (identifier, identifier),
            (account_basis, fixed_question),
        ):
            with self.subTest(reply=reply):
                self.invoke.reset_mock()
                self.connect.reset_mock()
                self.invoke.return_value = self.completion({'clarification': reply})

                result = self.workflow.run_sql('Which customers have annual contracts above $35,000?')

                self.assertEqual(result['outcome'], 'clarification')
                self.assertEqual(result['clarification'], expected)
                attempt, = self.saved(result)['attempts']
                self.assertNotIn('sql_execution', attempt)
                self.invoke.assert_called_once()
                self.connect.assert_not_called()

    def test_invalid_request_and_oversized_prompt_skip_generation(self):
        for inputs, reason in (
            ({'question': ' '}, 'invalid_input'),
            ({'question': 'List contracts.', 'account_id': ''}, 'invalid_input'),
            ({'question': 'List contracts.', 'reference_date': '2026-02-30'}, 'invalid_input'),
            ({'question': 'é' * 2000}, 'prompt_too_long'),
        ):
            with self.subTest(reason=reason), patch('conduit.sql_candidate.MAX_PROMPT_BYTES', 4608):
                self.invoke.reset_mock()
                self.connect.reset_mock()
                result = self.workflow.run_sql(**inputs)

                self.assertEqual((result['outcome'], result['reason']), ('rejected', reason))
                record = self.saved(result)
                self.assertEqual(record['attempts'], [])
                self.assertNotIn('input', record)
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

        question = "List this account's contract values and dates."
        result = self.workflow.run_sql(question, account_id='A000003', reference_date='2026-06-30')

        self.assertEqual(result['outcome'], 'answer')
        self.assertEqual(result['sql'], READ)
        self.assertEqual(result['rows'], self.rows)
        self.assertEqual(self.invoke.call_count, 2)
        self.assertEqual([call.args[1] for call in self.read.call_args_list], [BAD_COLUMN, READ])
        record = self.saved(result)
        first, second = record['attempts']
        self.assertNotEqual(first['attempt_id'], second['attempt_id'])
        self.assertEqual(first['sql_execution']['outcome'], 'failure')
        self.assertEqual(first['sql_execution']['reason'], 'database_error')
        self.assertEqual(first['sql_execution']['sqlstate'], '42703')
        self.assertGreaterEqual(first['sql_execution']['execution_seconds'], 0)
        self.assertEqual(second['sql_execution']['outcome'], 'success')
        self.assertNotIn('private server detail', json.dumps(record))
        prompt = self.invoke.call_args.args[1]
        self.assertLessEqual(len(prompt.encode('utf-8')), 4096)
        self.assertNotIn('INVENTED EXAMPLES', prompt)
        self.assertNotIn('private server detail', prompt)
        request = json.loads(prompt.split('\nACTUAL REQUEST:\n', 1)[1])
        self.assertEqual(request, {
            'question': question,
            'account_id': 'A000003',
            'reference_date': '2026-06-30',
            'next_quarter_start': '2026-07-01',
            'next_quarter_end': '2026-10-01',
            'repair': {
                'failed_sql': BAD_COLUMN,
                'hint': 'PostgreSQL could not resolve a column. Check column names and aliases.',
            },
        })

    def test_two_eligible_read_errors_end_in_failure(self):
        revised = 'SELECT account_id, count(*) FROM public.contracts'
        self.invoke.side_effect = [self.candidate(BAD_COLUMN), self.candidate(revised)]
        self.read.side_effect = [UndefinedColumn('first failure'), GroupingError('second failure')]

        result = self.workflow.run_sql('List contract values and dates.')

        self.assertEqual((result['outcome'], result['reason']), ('failure', 'repair_exhausted'))
        self.assertEqual(result['sqlstate'], '42803')
        self.assertNotIn('rows', result)
        self.assertEqual(self.invoke.call_count, 2)
        self.assertEqual([call.args[1] for call in self.read.call_args_list], [BAD_COLUMN, revised])
        record = self.saved(result)
        self.assertEqual(record['result']['reason'], 'repair_exhausted')
        self.assertEqual([a['sql_execution']['sqlstate'] for a in record['attempts']], ['42703', '42803'])

    def test_repair_that_needs_clarification_or_is_unusable_ends_without_another_read(self):
        for response, outcome, reason in (
            (self.completion({'clarification': 'Which account?'}), 'clarification', None),
            (self.candidate(READ, done_reason='length'), 'failure', 'invalid_model_response'),
            (self.candidate('DELETE FROM public.contracts'), 'rejected', 'prohibited'),
        ):
            with self.subTest(outcome=outcome):
                self.invoke.reset_mock()
                self.connect.reset_mock()
                self.read.reset_mock()
                self.invoke.side_effect = [self.candidate(BAD_COLUMN), response]
                self.read.side_effect = UndefinedColumn('private server detail')

                result = self.workflow.run_sql('List contract values and dates.')

                self.assertEqual((result['outcome'], result.get('reason')), (outcome, reason))
                self.assertNotIn('rows', result)
                self.assertEqual(self.invoke.call_count, 2)
                self.connect.assert_called_once_with()
                self.assertEqual([call.args[1] for call in self.read.call_args_list], [BAD_COLUMN])

    def test_generation_quota_stops_before_sql_execution_or_repair(self):
        native = gemini_model(lambda _: httpx.Response(429, json={'error': {'code': 429}}))
        self.addCleanup(native.client.close)
        self.invoke.side_effect = INVOKE_MODEL

        with patch('conduit.model.create_model', return_value=native) as factory:
            result = self.workflow.run_sql('List contract values and dates.')

        factory.assert_called_once_with()
        self.assertEqual((result['outcome'], result['reason']), ('failure', 'generation_rate_limited'))
        self.connect.assert_not_called()
        self.read.assert_not_called()
        attempt, = self.saved(result)['attempts']
        self.assertNotIn('sql_execution', attempt)


    def test_overlong_repair_prompt_stops_before_a_second_model_call(self):
        question = 'List contract values and dates.'
        initial = self.workflow.build_sql_prompt(question, None, self.workflow.REFERENCE_DATE.isoformat())
        sql = BAD_COLUMN + ' -- ' + 'é' * 3500
        self.invoke.return_value = self.candidate(sql)
        self.read.side_effect = UndefinedColumn('private server detail')

        with patch('conduit.sql_candidate.MAX_PROMPT_BYTES', len(initial.encode('utf-8'))):
            result = self.workflow.run_sql(question)

        self.assertEqual((result['outcome'], result['reason']), ('failure', 'repair_prompt_too_long'))
        self.assertEqual(result['sqlstate'], '42703')
        attempt, = self.saved(result)['attempts']
        self.assertEqual(attempt['sql_execution']['sqlstate'], '42703')
        self.invoke.assert_called_once()
        self.connect.assert_called_once_with()

    def test_save_failure_keeps_the_answer_and_reports_a_safe_error(self):
        self.invoke.return_value = self.candidate(READ)

        with patch.object(RunRecord, 'save', side_effect=OSError('private record location')):
            result = self.workflow.run_sql('List contract values and dates.')

        self.assertEqual(result['outcome'], 'answer')
        self.assertEqual(result['rows'], self.rows)
        self.assertIsNone(result['run_record_path'])
        self.assertEqual(result['record_error'], 'save_failed')
        self.assertNotIn('private record location', str(result))

    def test_empty_and_truncated_results_keep_columns_and_status_in_the_record(self):
        self.invoke.return_value = self.candidate(READ)
        for rows, truncated in (([], False), (self.rows * 100, True)):
            with self.subTest(truncated=truncated):
                self.read.return_value = {
                    'outcome': 'success', 'columns': self.columns, 'rows': rows, 'truncated': truncated,
                }

                result = self.workflow.run_sql('List contract values and dates.')

                self.assertEqual(result['outcome'], 'answer')
                self.assertEqual(result['columns'], self.columns)
                self.assertEqual(result['rows'], rows)
                self.assertIs(result['truncated'], truncated)
                saved_result = self.saved(result)['result']
                self.assertIs(saved_result['truncated'], truncated)
                self.assertEqual(saved_result['columns'], self.columns)
                self.assertEqual(len(saved_result['rows']), len(rows))

    def test_traced_repair_links_both_attempt_ids_to_one_request(self):
        responses = iter([BAD_COLUMN, READ])
        timeouts = []

        def respond(request):
            timeouts.append(request.extensions['timeout'])
            content = json.dumps({'sql': next(responses), 'row_meaning': ROW_MEANING})
            return gemini_response(content)

        native = gemini_model(respond)
        self.addCleanup(native.client.close)

        self.invoke.side_effect = INVOKE_MODEL
        self.read.side_effect = [UndefinedColumn('private server detail'), self.read.return_value]
        trace_client = TraceClient(api_url='http://127.0.0.1:1', api_key='test-key',
                                   auto_batch_tracing=False, info={'version': 'test'})
        self.addCleanup(trace_client.close)
        spans = []
        with (
            patch.dict(os.environ, LANGSMITH_TRACING='true', LANGSMITH_API_KEY='test-key'),
            patch('conduit.model.create_model', return_value=native),
            patch('langsmith.run_trees.get_cached_client', return_value=trace_client),
            patch.object(TraceClient, 'create_run', side_effect=lambda **span: spans.append(span)),
            patch.object(TraceClient, 'update_run'),
        ):
            result = self.workflow.run_sql('List contract values and dates.')

        self.assertEqual(result['outcome'], 'answer')
        self.assertEqual([item['read'] for item in timeouts], [120, 120])
        record = self.saved(result)
        self.assertEqual(record['tracing'], 'requested')
        request_id = UUID(record['request_id'])
        roots = {span['id'] for span in spans if span.get('parent_run_id') is None}
        self.assertEqual(roots, {request_id})
        llm_spans = [span for span in spans if span['run_type'] == 'llm']
        self.assertEqual(len(llm_spans), 2)
        self.assertEqual({span['id'] for span in llm_spans}, {UUID(a['attempt_id']) for a in record['attempts']})
        by_id = {span['id']: span for span in spans}
        for span in llm_spans:
            self.assertEqual(by_id[span['parent_run_id']]['parent_run_id'], request_id)

    def saved(self, result):
        self.assertIsNone(result['record_error'])
        path = Path(result['run_record_path'])
        self.assertEqual(path.stem, result['request_id'])
        return json.loads(path.read_text(encoding='utf-8'))
