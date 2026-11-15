from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from conduit import api


QUESTION = {'question': 'Show the active contracts.'}


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(TestClient(api.app))

    def test_health_and_invalid_input_do_not_invoke_workflows(self):
        with (
            patch.object(api, 'run_sql') as sql,
            patch.object(api, 'run_summary') as summary,
            patch.object(api, 'run_rag') as rag,
        ):
            self.assertEqual(self.client.get('/health').json(), {'status': 'ok'})
            for path, fields in (
                ('/sql', {'question': '  '}),
                ('/summary', {'question': 'x' * 2001}),
                ('/sql', {'question': 17}),
                ('/sql', dict(QUESTION, reference_date='2026-02-29')),
                ('/sql', dict(QUESTION, reference_date='20261020')),
                ('/summary', dict(QUESTION, document_id='d' * 65)),
                ('/summary', dict(QUESTION, account_id='a\0b')),
                ('/sql', dict(QUESTION, document_id='private-detail')),
                ('/rag', dict(QUESTION, document_id='d' * 65)),
            ):
                with self.subTest(path=path, fields=fields):
                    response = self.client.post(path, json=fields)
                    self.assertEqual(response.status_code, 422)
                    self.assertEqual(response.json(), {'outcome': 'rejected', 'reason': 'invalid_request'})
            for body in (b'{"question":', b'\xff'):
                malformed = self.client.post('/summary', content=body, headers={'content-type': 'application/json'})
                self.assertEqual(malformed.status_code, 422)
                self.assertEqual(malformed.json(), {'outcome': 'rejected', 'reason': 'invalid_request'})
            sql.assert_not_called()
            summary.assert_not_called()
            rag.assert_not_called()

    def test_summary_preserves_citations_and_selection(self):
        source = dict(citation_id='D1:p1', document_id='D1', account_id='A1', source_date='2026-10-01',
                      title='Account review', text='Review is due Friday.')
        summary = {'facts': [{'text': 'Review is due Friday.', 'citations': ['D1:p1']}], 'concerns': [], 'actions': []}
        result = dict(workflow='summary', outcome='answer', summary=summary, sources=[source], account_id='A1',
                      document_id='D1', reference_date='2026-10-15', request_id='request-1', record_error=None,
                      run_record_path='/private/path.json')
        with patch.object(api, 'run_summary', return_value=result) as run:
            response = self.client.post('/summary', json=dict(QUESTION, document_id='D1', reference_date='2026-10-15'))
        self.assertEqual(response.status_code, 200)
        run.assert_called_once_with(question=QUESTION['question'], document_id='D1', account_id=None,
                                    reference_date='2026-10-15')
        self.assertEqual(response.json(), {key: value for key, value in result.items() if key != 'run_record_path'})

    def test_terminal_outcomes_and_safe_failure_responses(self):
        for path, outcome, details, status in (
            ('summary', 'clarification', {'reason': 'select_document'}, 200),
            ('summary', 'insufficient_evidence', {'reason': 'document_not_available'}, 200),
            ('sql', 'clarification', {'clarification': 'Which account?'}, 200),
            ('sql', 'rejected', {'reason': 'prohibited'}, 422),
            ('sql', 'failure', {'reason': 'database_error'}, 500),
            ('rag', 'clarification', {'reason': 'account_document_conflict'}, 200),
            ('rag', 'insufficient_evidence', {'reason': 'no_supported_answer'}, 200),
            ('rag', 'rejected', {'reason': 'invalid_input'}, 422),
            ('rag', 'failure', {'reason': 'database_failed'}, 500),
        ):
            with self.subTest(outcome=outcome, path=path):
                result = dict(workflow=path, outcome=outcome, request_id='request-2', record_error='save_failed', **details)
                with patch.object(api, 'run_' + path, return_value=dict(result, run_record_path=None)) as run:
                    response = self.client.post('/' + path, json=QUESTION)
                arguments = dict(QUESTION, account_id=None, reference_date='2026-10-20')
                if path in ('summary', 'rag'):
                    arguments['document_id'] = None
                run.assert_called_once_with(**arguments)
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json(), result)

    def test_rag_preserves_the_validated_answer_scope_and_sources(self):
        question = 'What did the account ask for?'
        sources = [dict(
            account_id='A1', document_id='D1', passage_number=2, citation_id='D1:p2',
            title='Account review', source_date='2026-10-15', text='The account asked for training.', distance=0.1,
        )]
        answer = {
            'claims': [{'text': 'The account asked for training.', 'citations': ['D1:p2']}],
            'missing_evidence': 'A date was not documented.',
        }
        result = dict(workflow='rag', outcome='answer', answer=answer, sources=sources, account_id='A1',
                      document_id='D1', reference_date='2026-10-15', request_id='rag-1', record_error=None)
        with patch.object(api, 'run_rag', return_value=dict(result, run_record_path='/private')) as run:
            response = self.client.post('/rag', json=dict(question=question, document_id='D1',
                                                         reference_date='2026-10-15'))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), result)
        run.assert_called_once_with(question=question, account_id=None, document_id='D1', reference_date='2026-10-15')


    def test_provider_limits_return_http_429_and_retry_after(self):
        for path, reason in (
            ('sql', 'generation_rate_limited'),
            ('summary', 'generation_daily_quota_exhausted'),
            ('rag', 'embedding_rate_limited'),
        ):
            with self.subTest(path=path), patch.object(
                api, 'run_' + path,
                return_value=dict(outcome='failure', workflow=path, reason=reason, retry_after=20),
            ):
                response = self.client.post('/' + path, json={'question': 'What happened?'})
                self.assertEqual(response.status_code, 429)
                self.assertEqual(response.headers['Retry-After'], '20')
                self.assertEqual(response.json()['reason'], reason)

    def test_sql_http_matches_the_graph_record_and_preserves_exact_types(self):
        sql = (
            'SELECT annual_value_usd, end_date, renewal_date FROM public.contracts '
            "WHERE account_id = 'A1' AND annual_value_usd > 1000.00"
        )
        completion = AIMessage(
            content=json.dumps({'sql': sql, 'row_meaning': 'One row per qualifying contract.'}),
            response_metadata={'finish_reason': 'STOP'},
        )
        columns = [{'name': name, 'type_oid': oid} for name, oid in (
            ('annual_value_usd', 1700), ('end_date', 1082), ('renewal_date', 1082),
        )]
        read = dict(outcome='success', columns=columns, rows=[(Decimal('1500.00'), date(2027, 2, 3), None)],
                    truncated=False)
        with (
            TemporaryDirectory() as directory,
            patch('conduit.sql_workflow.RUN_DIRECTORY', Path(directory)),
            patch('conduit.sql_workflow.get_tracing_mode', return_value='disabled'),
            patch('conduit.model.get_tracing_mode', return_value='disabled'),
            patch.dict(os.environ, GEMINI_API_KEY='test-gemini-key'),
            patch('conduit.model.ChatGoogleGenerativeAI.invoke', return_value=completion) as generate,
            patch('conduit.sql_execution.connect_reader'),
            patch('conduit.sql_execution._read_query', return_value=read) as execute,
        ):
            response = self.client.post('/sql', json=dict(QUESTION, account_id='A1'))
            self.assertEqual(response.status_code, 200)
            result = response.json()
            files = list(Path(directory).glob('*.json'))
            self.assertEqual(len(files), 1)
            record = json.loads(files[0].read_text(encoding='utf-8'))
        self.assertEqual(result['request_id'], record['request_id'])
        self.assertEqual(result['rows'], [['1500.00', '2027-02-03', None]])
        self.assertEqual(result['rows'], record['result']['rows'])
        self.assertEqual(result['columns'], columns)
        self.assertEqual(result['sql'], sql)
        self.assertEqual(result['reference_date'], '2026-10-20')
        self.assertEqual(result['account_id'], 'A1')
        self.assertEqual(result['interpreted_filters'], [
            {'clause': 'WHERE', 'expression': "account_id = 'A1' AND annual_value_usd > 1000.00"},
        ])
        self.assertIn('Returned 1 row.', result['explanation'])
        self.assertNotIn('run_record_path', result)
        self.assertEqual(len(record['attempts']), 1)
        generate.assert_called_once()
        execute.assert_called_once()

    def test_sql_presents_nested_filters_and_distinguishes_empty_and_truncated_rows(self):
        sql = (
            'WITH totals AS (SELECT a.account_id, count(c.contract_id) FILTER (WHERE c.renewal_date IS NULL) AS n '
            'FROM public.accounts AS a LEFT JOIN public.contracts AS c ON a.account_id = c.account_id '
            "AND c.end_date > DATE '2026-10-20' WHERE a.account_id >= 'A1' "
            'GROUP BY a.account_id HAVING count(c.contract_id) > 0) '
            'SELECT account_id, n FROM totals WHERE n > 1'
        )
        columns = [{'name': 'account_id', 'type_oid': 25}, {'name': 'n', 'type_oid': 20}]
        for rows, truncated, expected in (
            ([], False, 'The query returned no rows.'),
            ([('A1', 2)] * 100, True, 'Showing the first 100 rows. The query returned more.'),
        ):
            with self.subTest(truncated=truncated):
                result = dict(workflow='sql', outcome='answer', sql=sql, columns=columns, rows=rows,
                              truncated=truncated, row_meaning='One row per account.', account_id=None,
                              reference_date='2026-10-20', request_id='request-3', record_error=None)
                with patch.object(api, 'run_sql', return_value=result):
                    response = self.client.post('/sql', json=QUESTION)
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(result['columns'], columns)
                self.assertEqual(len(result['rows']), len(rows))
                self.assertIs(result['truncated'], truncated)
                self.assertIn(expected, result['explanation'])
                self.assertCountEqual([item['clause'] for item in result['interpreted_filters']],
                                      ['WHERE', 'WHERE', 'JOIN ON', 'HAVING', 'FILTER'])
                self.assertIn({'clause': 'FILTER', 'expression': 'c.renewal_date IS NULL'},
                              result['interpreted_filters'])

    def test_overlapping_post_returns_busy_and_exception_releases_lock(self):
        started, release = Event(), Event()

        def fail(**_):
            started.set()
            if not release.wait(10):
                raise AssertionError('The concurrent request did not release the fixture.')
            raise RuntimeError('private-provider-detail')

        with (
            self.assertLogs('uvicorn.error', level='ERROR') as logs,
            patch.object(api, 'run_sql', side_effect=fail),
            patch.object(api, 'run_summary', return_value=dict(workflow='summary', outcome='clarification')) as summary,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            first = pool.submit(self.client.post, '/sql', json=QUESTION)
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(self.client.get('/health').status_code, 200)
                self.assertEqual(self.client.post('/rag', json=QUESTION).status_code, 503)
                busy = self.client.post('/summary', json=QUESTION)
                self.assertEqual(busy.status_code, 503)
                self.assertEqual(busy.json()['reason'], 'inference_busy')
                summary.assert_not_called()
            finally:
                release.set()
            failed = first.result(timeout=5)
            self.assertEqual(failed.status_code, 500)
            self.assertEqual(failed.json(), dict(workflow='sql', outcome='failure', reason='unexpected_error'))
            self.assertEqual(self.client.post('/summary', json=QUESTION).status_code, 200)
        self.assertEqual(logs.output, ['ERROR:uvicorn.error:Unexpected sql workflow error (RuntimeError).'])

    def test_sql_answer_survives_unreliable_filter_rendering(self):
        for predicate in ('1 OPERATOR(pg_catalog.=) ANY (SELECT 1)', '(NOT TRUE) IN (TRUE, FALSE)'):
            with self.subTest(predicate=predicate):
                sql = 'SELECT 1 WHERE ' + predicate
                result = dict(workflow='sql', outcome='answer', sql=sql, columns=[{'name': '?column?', 'type_oid': 23}],
                              rows=[(1,)], truncated=False, row_meaning='One row for the match.', account_id=None,
                              reference_date='2026-10-20', request_id='request-4', record_error=None)
                with (
                    self.assertLogs('uvicorn.error', level='WARNING'),
                    patch.object(api, 'run_sql', return_value=result),
                ):
                    response = self.client.post('/sql', json=QUESTION)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()['sql'], sql)
                self.assertEqual(response.json()['rows'], [[1]])
                self.assertEqual(response.json()['interpreted_filters'], [{'clause': 'WHERE', 'expression': None}])
