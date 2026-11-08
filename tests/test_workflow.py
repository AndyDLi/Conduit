from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import date
from io import StringIO
import json
import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4
import warnings

import httpx
from langsmith import Client as TraceClient
from ollama import Client
import psycopg
from psycopg import sql

from conduit.db.bootstrap import bootstrap
from conduit.db.connection import connect
from conduit.model import MODEL, InvalidModelResponse, create_model
from conduit.run_record import RunRecord
from conduit import workflow


class ObservedConnection(psycopg.Connection):
    def execute(self, query, params=None, **kwargs):
        if isinstance(query, str) and query.lstrip().upper().startswith('SELECT'):
            settings = super().execute(
                "SELECT current_setting('transaction_read_only'), current_setting('statement_timeout'), "
                "current_setting('lock_timeout')"
            ).fetchone()
            self.observations.append((query, settings))
        return super().execute(query, params, **kwargs)


class WorkflowFixture(unittest.TestCase):
    def setUp(self):
        self.connections = []
        self.enterContext(patch('conduit.workflow.connect', side_effect=AssertionError('Unexpected database access.')))
        self.enterContext(patch.dict(os.environ, LANGSMITH_TRACING='false', LANGSMITH_API_KEY=''))
        self.enterContext(
            patch('socket.socket.connect', side_effect=AssertionError('Unexpected HTTP network access.'))
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.enterContext(patch.object(workflow, 'RUN_DIRECTORY', self.directory, create=True))
        self.state = {'question': 'Summarize this document.', 'document_id': 'D1',
                      'account_id': 'A1', 'reference_date': '2026-10-20'}
        self.answer = {
            'facts': [{'text': 'A stated fact.', 'citations': ['D1:p1']}],
            'concerns': [{'text': 'The schedule is uncertain.', 'citations': ['D1:p2']}],
            'actions': [{'task': 'Send checklist', 'owner': None, 'due_date': None,
                         'completion': None, 'citations': ['D1:p1']}],
        }
        self.requests = []
        self.response = self.completion(json.dumps(self.answer))

        def respond(request):
            self.requests.append(request)
            self.assertTrue(all(connection.closed for connection in self.connections))
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

        def client(**kwargs):
            native = Client(**kwargs, transport=httpx.MockTransport(respond))
            self.addCleanup(native.close)
            return native

        self.enterContext(patch('langchain_ollama.chat_models.Client', side_effect=client))
        self.model = create_model()
        self.trace_client = TraceClient(api_url='http://127.0.0.1:1', api_key='test-key',
                                        auto_batch_tracing=False, info={'version': 'test'})
        self.addCleanup(self.trace_client.close)
        self.enterContext(patch('langsmith.run_trees.get_cached_client', return_value=self.trace_client))

    def run_request(self, **changes):
        return workflow.run_summary(**dict(self.state, model=self.model, **changes))

    def completion(self, text, reason='stop'):
        return httpx.Response(200, json={
            'model': MODEL, 'message': {'role': 'assistant', 'content': text},
            'done': True, 'done_reason': reason, 'prompt_eval_count': 19, 'eval_count': 6,
        })


class DatabaseWorkflowFixture(WorkflowFixture):
    def setUp(self):
        super().setUp()
        admin = connect()
        admin.autocommit = True
        self.addCleanup(admin.close)
        self.database = 'conduit_test_' + uuid4().hex
        admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(self.database)))
        self.addCleanup(admin.execute, sql.SQL('DROP DATABASE {}').format(sql.Identifier(self.database)))
        self.db = psycopg.connect(dbname=self.database, connect_timeout=5)
        self.addCleanup(self.db.close)
        bootstrap(self.db)
        with self.db.transaction():
            self.db.execute("INSERT INTO accounts VALUES ('A1', 'First', NULL), ('A2', 'Other', NULL)")
            self.db.execute("""INSERT INTO documents VALUES
                ('D1', 'A1', 'Selected note', 'account_note', '2026-08-21'),
                ('D2', 'A2', 'Other account', 'account_note', '2026-08-20'),
                ('D3', 'A1', 'Future note', 'account_note', '2026-10-21'),
                ('D4', 'A1', 'Other note', 'account_note', '2026-08-20'),
                ('D5', 'A1', 'Empty note', 'account_note', '2026-08-20')""")
            self.db.execute("""INSERT INTO document_passages VALUES
                ('D1', 2, 'The schedule is uncertain. Due date not recorded.'),
                ('D1', 1, 'A stated fact. Action: send checklist. Owner not recorded.'),
                ('D2', 1, 'OTHER_ACCOUNT_TEXT'), ('D3', 1, 'FUTURE_TEXT'), ('D4', 1, 'OTHER_DOCUMENT_TEXT')""")
        self.enterContext(patch('conduit.workflow.connect', side_effect=self.open_connection))

    def open_connection(self):
        connection = ObservedConnection.connect(dbname=self.database, connect_timeout=5)
        connection.observations = []
        self.connections.append(connection)
        self.addCleanup(connection.close)
        return connection


class DocumentLoaderTests(DatabaseWorkflowFixture):
    def test_loads_only_selected_document_in_passage_order_and_derives_account(self):
        loaded = workflow.load_document(dict(self.state, account_id=None))
        self.assertEqual(loaded['account_id'], 'A1')
        self.assertEqual(loaded['document'], {'document_id': 'D1', 'account_id': 'A1',
                                            'title': 'Selected note', 'source_date': '2026-08-21'})
        self.assertEqual([item['citation_id'] for item in loaded['passages']], ['D1:p1', 'D1:p2'])
        self.assertEqual([item['text'] for item in loaded['passages']], [
            'A stated fact. Action: send checklist. Owner not recorded.',
            'The schedule is uncertain. Due date not recorded.',
        ])
        self.assertNotIn('OTHER_', json.dumps(loaded))
        self.assertTrue(all(connection.closed for connection in self.connections))
        self.assertTrue(all(settings == ('on', '2s', '2s') for connection in self.connections
                            for _, settings in connection.observations))

    def test_conflicting_selection_clarifies_before_fetching_passages(self):
        loaded = workflow.load_document(dict(self.state, account_id='A2'))
        self.assertEqual(loaded['result']['outcome'], 'clarification')
        self.assertNotIn('passages', loaded)
        self.assertFalse(any('document_passages' in query for connection in self.connections
                             for query, _ in connection.observations))
        self.assertTrue(all(connection.closed for connection in self.connections))

    def test_unknown_future_and_empty_documents_have_no_usable_evidence(self):
        for document in ['missing', 'D3', 'D5', "D1' OR '1'='1"]:
            with self.subTest(document=document):
                loaded = workflow.load_document(dict(self.state, document_id=document))
                self.assertEqual(loaded['result']['outcome'], 'insufficient_evidence')
                self.assertNotIn('passages', loaded)

    def test_source_length_includes_separators_and_never_truncates_multibyte_text(self):
        for text, other, rejected in [('x' * 3997, 'y', False), ('x' * 3998, 'y', True),
                                      ('é' * 2000, 'y', False)]:
            with self.db.transaction():
                self.db.execute("UPDATE document_passages SET text=%s WHERE document_id='D1' AND passage_number=1",
                                (text,))
                self.db.execute("UPDATE document_passages SET text=%s WHERE document_id='D1' AND passage_number=2",
                                (other,))
            loaded = workflow.load_document(self.state)
            if rejected:
                self.assertEqual(loaded['result']['outcome'], 'rejected')
                self.assertNotIn('passages', loaded)
            else:
                self.assertEqual(loaded['passages'][0]['text'], text)


class GraphTests(DatabaseWorkflowFixture):
    def test_graph_runs_load_generate_validate_once_and_returns_cited_summary(self):
        record = RunRecord('summary')
        graph = workflow.build_summary_graph(self.model, record)
        updates = list(graph.stream(self.state, stream_mode='updates'))
        self.assertEqual([next(iter(update)) for update in updates],
                         ['load_document', 'generate_summary', 'validate_summary'])
        result = updates[-1]['validate_summary']['result']
        self.assertEqual(result['outcome'], 'answer')
        self.assertEqual(result['summary'], self.answer)
        self.assertEqual([source['citation_id'] for source in result['sources']], ['D1:p1', 'D1:p2'])
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(len(record.data['attempts']), 1)
        self.assertNotIn('OTHER_', json.loads(self.requests[0].content)['messages'][0]['content'])

    def test_early_outcomes_and_full_prompt_overflow_never_invoke_model(self):
        for state in [dict(self.state, document_id=None), dict(self.state, document_id='D3'),
                      dict(self.state, account_id='A2')]:
            record = RunRecord('summary')
            result = workflow.build_summary_graph(self.model, record).invoke(state)['result']
            self.assertIn(result['outcome'], ['clarification', 'insufficient_evidence'])
            self.assertEqual(record.data['attempts'], [])
        with self.db.transaction():
            self.db.execute("UPDATE document_passages SET text=%s WHERE document_id='D1' AND passage_number=1",
                            ('é' * 2000,))
        record = RunRecord('summary')
        result = workflow.build_summary_graph(self.model, record).invoke(self.state)['result']
        self.assertEqual(result['outcome'], 'rejected')
        self.assertEqual(record.data['attempts'], [])
        self.assertEqual(self.requests, [])

    def test_summary_prompt_accepts_4608_bytes_and_rejects_one_more(self):
        loaded = workflow.load_document(self.state)
        base = workflow.build_prompt('', loaded['document'], loaded['passages'], self.state['reference_date'])
        pairs, extra = divmod(4608 - len(base.encode('utf-8')), 2)
        question = 'é' * pairs + 'x' * extra

        record = RunRecord('summary')
        result = workflow.build_summary_graph(self.model, record).invoke(dict(self.state, question=question))['result']
        self.assertEqual(result['outcome'], 'answer')
        attempt, = record.data['attempts']
        prompt = attempt['prompt']
        self.assertEqual(len(prompt.encode('utf-8')), 4608)
        self.assertEqual(json.loads(prompt.split('\nACTUAL REQUEST:\n', 1)[1])['question'], question)

        overflow = RunRecord('summary')
        result = workflow.build_summary_graph(self.model, overflow).invoke(dict(self.state, question=question + 'x'))
        self.assertEqual(result['result']['reason'], 'prompt_too_long')
        self.assertEqual(overflow.data['attempts'], [])
        self.assertEqual(len(self.requests), 1)

    def test_default_summary_uses_a_240_second_read_timeout(self):
        prepared = workflow.create_summary_model()
        record = RunRecord('summary')
        result = workflow.build_summary_graph(prepared, record).invoke(self.state)['result']
        self.assertEqual(result['outcome'], 'answer')
        self.assertEqual(self.requests[0].extensions['timeout']['read'], 240)
        self.assertEqual(self.requests[0].extensions['timeout']['connect'], 3)

    def test_model_json_and_citation_failures_stop_after_one_attempt(self):
        wrong_citation = deepcopy(self.answer)
        wrong_citation['facts'][0]['citations'] = ['D2:p1']
        for response, exception in [(httpx.ReadTimeout('private-detail'), httpx.ReadTimeout),
                                    (self.completion('not JSON'), ValueError),
                                    (self.completion('partial', 'length'), InvalidModelResponse),
                                    (self.completion(json.dumps(wrong_citation)), ValueError)]:
            self.requests.clear()
            self.response = response
            record = RunRecord('summary')
            with self.assertRaises(exception):
                workflow.build_summary_graph(self.model, record).invoke(self.state)
            self.assertEqual(len(self.requests), 1)
            self.assertEqual(len(record.data['attempts']), 1)

    def test_summary_model_uses_768_tokens_and_json_schema_without_changing_smoke_model(self):
        prepared = workflow.create_summary_model(self.model)
        record = RunRecord('summary')
        workflow.build_summary_graph(prepared, record).invoke(self.state)
        payload = json.loads(self.requests[0].content)
        self.assertEqual(payload['options']['num_predict'], 768)
        self.assertEqual(payload['options']['num_ctx'], 4096)
        self.assertEqual(self.requests[0].extensions['timeout']['read'], 120)
        self.assertIs(payload['stream'], False)
        self.assertEqual(set(payload['format']['properties']), {'facts', 'concerns', 'actions'})
        self.assertEqual(record.data['attempts'][0]['settings']['format'], payload['format'])
        self.assertEqual(self.model.num_predict, 128)


class RequestTests(DatabaseWorkflowFixture):
    def test_request_saves_result_and_returns_exact_path_with_independent_ids(self):
        first = self.run_request()
        second = self.run_request()
        self.assertNotEqual(first['request_id'], second['request_id'])
        for result in [first, second]:
            saved = json.loads(Path(result['run_record_path']).read_text())
            self.assertEqual(saved['request_id'], result['request_id'])
            self.assertEqual(saved['outcome'], 'success')
            self.assertEqual(saved['result']['summary'], self.answer)
            self.assertEqual(saved['result']['outcome'], 'answer')
            self.assertEqual(saved['input']['document_id'], 'D1')
            self.assertIsNone(result['record_error'])
            self.assertEqual(len(saved['attempts']), 1)
        self.assertEqual(len(list(self.directory.glob('*.json'))), 2)
        self.assertEqual(len(self.requests), 2)

    def test_model_and_storage_errors_return_safe_failure_with_original_type(self):
        self.response = httpx.ReadTimeout('private-provider-detail')
        result = self.run_request()
        self.assertEqual(result['outcome'], 'failure')
        self.assertNotIn('private-', json.dumps(result))
        saved = json.loads(Path(result['run_record_path']).read_text())
        self.assertEqual(saved['error'], 'ReadTimeout')
        self.assertIsNone(saved['attempts'][0]['usage_metadata'])
        with patch('conduit.workflow.connect', side_effect=RuntimeError('private-database-detail')):
            result = self.run_request()
        saved = json.loads(Path(result['run_record_path']).read_text())
        self.assertEqual(result['outcome'], 'failure')
        self.assertEqual(saved['error'], 'RuntimeError')
        self.assertEqual(saved['attempts'], [])
        self.assertNotIn('private-', json.dumps(result))

    def test_cli_save_failure_preserves_answer_or_model_failure_and_exits_nonzero(self):
        for response, expected in [(self.completion(json.dumps(self.answer)), 'answer'),
                                   (httpx.ReadTimeout('private-model-detail'), 'failure')]:
            self.response = response
            output, errors = StringIO(), StringIO()
            with patch.object(RunRecord, 'save', side_effect=OSError('private-filesystem-detail')):
                with patch('sys.argv', ['conduit.workflow', '--document-id', 'D1', '--account-id', 'A1']):
                    with redirect_stdout(output), redirect_stderr(errors):
                        status = workflow.main()
            result = json.loads(output.getvalue())
            self.assertEqual(status, 1)
            self.assertEqual(result['outcome'], expected)
            self.assertEqual(result['record_error'], 'save_failed')
            self.assertIsNone(result['run_record_path'])
            self.assertIn('record', errors.getvalue())
            self.assertNotIn('private-', output.getvalue() + errors.getvalue())

    def test_request_clock_includes_validation_but_excludes_saving(self):
        from conduit.summary import parse_summary

        clock = [0]
        original_save = RunRecord.save

        def respond(request):
            clock[0] = 3
            return self.response

        def validate(text, passages):
            parsed = parse_summary(text, passages)
            clock[0] = 8
            return parsed

        def save(record, directory):
            clock[0] = 15
            return original_save(record, directory)

        with patch('conduit.run_record.perf_counter', side_effect=lambda: clock[0]):
            with patch('conduit.model.perf_counter', side_effect=lambda: clock[0]):
                with patch.object(httpx.MockTransport, 'handle_request', side_effect=respond):
                    with patch('conduit.workflow.parse_summary', side_effect=validate):
                        with patch.object(RunRecord, 'save', autospec=True, side_effect=save):
                            result = self.run_request()
        saved = json.loads(Path(result['run_record_path']).read_text())
        self.assertEqual(saved['request_seconds'], 8)
        self.assertEqual(saved['attempts'][0]['model_seconds'], 3)

    def test_graph_trace_parentage_and_optional_delivery_keep_one_model_attempt(self):
        from langsmith.utils import LangSmithConnectionError

        for mode in ['disabled', 'missing_key', 'enabled', 'unavailable']:
            starts = []
            os.environ.update(LANGSMITH_TRACING='false' if mode == 'disabled' else 'true',
                              LANGSMITH_API_KEY='' if mode == 'missing_key' else 'test-key')

            def create(**kwargs):
                starts.append(kwargs)
                if mode == 'unavailable':
                    raise LangSmithConnectionError('private-trace-detail')

            with patch.object(TraceClient, 'create_run', side_effect=create), patch.object(TraceClient, 'update_run'):
                with patch.object(logging.Logger, 'handle'), warnings.catch_warnings(record=True):
                    result = self.run_request()
            self.assertEqual(result['outcome'], 'answer')
            saved = json.loads(Path(result['run_record_path']).read_text())
            self.assertEqual(len(saved['attempts']), 1)
            if mode in ['disabled', 'missing_key']:
                self.assertEqual(starts, [])
                continue
            models = [span for span in starts if span['run_type'] == 'llm']
            self.assertEqual(len(models), 1)
            self.assertEqual(str(models[0]['id']), saved['attempts'][0]['attempt_id'])
            parents = {str(span['id']): str(span.get('parent_run_id')) for span in starts}
            ancestor = str(models[0].get('parent_run_id'))
            seen = set()
            while ancestor != result['request_id']:
                self.assertNotIn(ancestor, seen)
                seen.add(ancestor)
                self.assertIn(ancestor, parents)
                ancestor = parents[ancestor]


class BoundaryTests(WorkflowFixture):
    def test_missing_selection_never_connects_to_database(self):
        with patch('conduit.workflow.connect', side_effect=AssertionError('Database must not be queried.')):
            for document in [None, '   ']:
                loaded = workflow.load_document(dict(self.state, document_id=document))
                self.assertEqual(loaded['result']['outcome'], 'clarification')

    def test_database_errors_remain_visible_to_request_boundary(self):
        with patch('conduit.workflow.connect', side_effect=RuntimeError('Controlled database failure')):
            with self.assertRaisesRegex(RuntimeError, 'database failure'):
                workflow.load_document(self.state)

    def test_bad_public_inputs_are_rejected_before_query_trace_or_model(self):
        for changes in [dict(question=None), dict(question='private-' + 'x' * 2000),
                        dict(document_id=[]), dict(account_id='x' * 65), dict(reference_date='20261020')]:
            with patch('conduit.workflow.connect', side_effect=AssertionError('Unexpected database access.')):
                result = self.run_request(**changes)
            self.assertEqual(result['outcome'], 'rejected')
            saved_text = Path(result['run_record_path']).read_text()
            self.assertNotIn('private-', saved_text)
            self.assertEqual(json.loads(saved_text)['attempts'], [])
        self.assertEqual(self.requests, [])

    def test_clarification_is_operational_success_with_zero_attempts(self):
        result = self.run_request(document_id=None)
        saved = json.loads(Path(result['run_record_path']).read_text())
        self.assertEqual(result['outcome'], 'clarification')
        self.assertEqual(saved['outcome'], 'success')
        self.assertEqual(saved['result']['outcome'], 'clarification')
        self.assertEqual(saved['attempts'], [])

    def test_unexpected_graph_errors_are_recorded_then_reraised(self):
        for error in [RuntimeError('Unexpected node failure'), ValueError('Unexpected node failure')]:
            with self.subTest(error=type(error).__name__):
                with patch('conduit.workflow.build_summary_graph') as build:
                    build.return_value.invoke.side_effect = error
                    with self.assertRaises(type(error)) as raised:
                        self.run_request()
                self.assertIs(raised.exception, error)
        saved = [json.loads(path.read_text()) for path in self.directory.glob('*.json')]
        self.assertEqual(len(saved), 2)
        self.assertEqual({record['error'] for record in saved}, {'RuntimeError', 'ValueError'})
        self.assertTrue(all(record['outcome'] == 'failure' for record in saved))
        self.assertTrue(all(record['result']['reason'] == 'unexpected_error' for record in saved))
        self.assertEqual(self.requests, [])
