import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import date
from decimal import Decimal
import json
import os
from pathlib import Path
import socket
from time import sleep
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import DEFAULT, patch
from uuid import uuid4

from anyio.streams.memory import MemoryObjectSendStream
import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from google import genai
from google.genai.types import HttpOptions
from langchain_core.messages import AIMessage

from langgraph.runtime import RunControl
from langsmith import Client as TraceClient
from redis import Redis, RedisError

from conduit import api, chat_workflow, model, rag_workflow, response_cache, retrieval, sql_workflow, workflow

SOCKET_CONNECT = socket.socket.connect


QUESTION = {'question': 'Show the active contracts.'}


class FrontendCorsTests(unittest.TestCase):
    def test_loopback_is_default_and_can_be_disabled(self):
        origin = 'http://127.0.0.1:3000'
        headers = {'Origin': origin, 'Access-Control-Request-Method': 'POST'}
        for settings, expected in (({}, origin), ({'CONDUIT_FRONTEND_ORIGIN': ''}, None)):
            with self.subTest(settings=settings):
                application = FastAPI()
                with patch.dict(os.environ, settings, clear=True):
                    api._configure_frontend_cors(application)
                with TestClient(application) as client:
                    response = client.options('/chat', headers=headers)
                self.assertEqual(response.headers.get('Access-Control-Allow-Origin'), expected)

    def test_only_the_configured_origin_receives_browser_permission(self):
        application = FastAPI()
        origin = 'http://127.0.0.1:3001'
        with patch.dict(os.environ, {'CONDUIT_FRONTEND_ORIGIN': origin}):
            api._configure_frontend_cors(application)
        with TestClient(application) as client:
            headers = {
                'Access-Control-Request-Method': 'POST',
                'Access-Control-Request-Headers': 'Content-Type',
            }
            allowed = client.options('/chat', headers=dict(headers, Origin=origin))
            denied = client.options('/chat', headers=dict(headers, Origin='http://127.0.0.1:3000'))
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(allowed.headers['Access-Control-Allow-Origin'], origin)
        self.assertNotIn('Access-Control-Allow-Credentials', allowed.headers)
        self.assertEqual(denied.status_code, 400)
        self.assertNotIn('Access-Control-Allow-Origin', denied.headers)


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


def gemini_sse(text, *, output_tokens, finish=False, continuation=False):
    candidate = {'content': {'role': 'model', 'parts': [{'text': text}]}}
    if finish:
        candidate['finishReason'] = 'STOP'
    if continuation:
        candidate.update(finishReason='CONTINUATION', continuationToken='dG9rZW4=')
    body = {
        'candidates': [candidate] if text is not None else [],
        'usageMetadata': {'promptTokenCount': 19, 'candidatesTokenCount': output_tokens,
                          'totalTokenCount': 19 + output_tokens},
    }
    return f'data: {json.dumps(body)}\n\n'.encode()


class ChatApiTests(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(TestClient(api.app))
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, LANGSMITH_TRACING='false', LANGSMITH_API_KEY='',
                                     GEMINI_API_KEY='test-gemini-key', CONDUIT_REDIS_PORT='',
                                     CONDUIT_CACHE_REVISION=''))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('Unexpected network access.')))
        for branch in (workflow, rag_workflow, sql_workflow):
            self.enterContext(patch.object(branch, 'RUN_DIRECTORY', self.directory))
        self.body = {'question': 'Summarize this document.', 'document_id': 'D1'}
        self.answer = {'facts': [{'text': 'The export issue was fixed.', 'citations': ['D1:p1']}],
                       'concerns': [], 'actions': []}
        document = dict(document_id='D1', account_id='A1', source_date='2026-10-01', title='Support update')
        self.source = dict(document, citation_id='D1:p1', passage_number=1, text='The export issue was fixed.')
        self.enterContext(patch.object(chat_workflow, 'document_header', return_value=('A1', date(2026, 10, 1))))
        self.load_document = self.enterContext(patch.object(
            workflow, 'load_document', wraps=workflow.load_document,
            return_value={'document': document, 'account_id': 'A1', 'passages': [self.source]},
        ))

    def use_gemini(self, *streams, stack=None):
        requests = []
        native = model._Gemini

        def respond(request):
            requests.append(request)
            return httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, stream=next(responses))

        responses = iter(streams)
        transport = httpx.MockTransport(respond)
        def create(*, client_args=None, **kwargs):
            return native(**kwargs, client_args=dict(client_args or {}, transport=transport))

        enter = stack.enter_context if stack else self.enterContext
        enter(patch.object(model, '_Gemini', side_effect=create))
        return requests

    def frames(self, answer):
        text = json.dumps(answer)
        split = len(text) // 2
        return (gemini_sse(text[:split], output_tokens=2), gemini_sse(text[split:], output_tokens=6, finish=True))

    def post_events(self, body):
        response = self.client.post('/chat', json=body)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['content-type'], 'application/x-ndjson')
        return [json.loads(line) for line in response.iter_lines()]

    async def stream_chat(self, send, *, body=None, asgi_spec='2.3'):
        body = json.dumps(self.body if body is None else body).encode()
        incoming = asyncio.Queue()
        incoming.put_nowait({'type': 'http.request', 'body': body, 'more_body': False})
        scope = {
            'type': 'http', 'asgi': {'version': '3.0', 'spec_version': asgi_spec}, 'http_version': '1.1',
            'method': 'POST', 'path': '/chat', 'query_string': b'', 'scheme': 'http',
            'headers': [(b'content-type', b'application/json')], 'server': ('test', 80), 'client': ('test', 1),
        }
        await asyncio.wait_for(api.app(scope, incoming.get, lambda message: send(message, incoming)), timeout=10)

    def enable_response_cache(self):
        self.enterContext(patch.dict(os.environ, CONDUIT_REDIS_PORT='6380', CONDUIT_CACHE_REVISION='test-v1',
                                     PGHOST='127.0.0.1', PGPORT='5433', PGDATABASE='conduit'))
        entries = {}
        read = self.enterContext(patch.object(Redis, 'get', side_effect=entries.get))

        def save(key, value, *, ex):
            entries[key] = value
            return True

        write = self.enterContext(patch.object(Redis, 'set', side_effect=save))
        return entries, read, write

    def test_summary_repeat_reuses_answer_with_inherited_document(self):
        entries, _, write = self.enable_response_cache()
        self.load_document.return_value = DEFAULT
        cursor = self.enterContext(patch.object(workflow, 'connect')).return_value.execute.return_value
        cursor.fetchone.return_value = ('A1', 'Support update', date(2026, 10, 1))
        cursor.fetchall.return_value = [(1, self.source['text'])]
        reply = b''.join(self.frames(self.answer))
        requests = self.use_gemini(httpx.ByteStream(reply), httpx.ByteStream(reply))
        fresh = self.post_events(self.body)[-1]['result']
        events = self.post_events({'question': self.body['question'], 'context': fresh['context']})
        reused = events[-1]['result']
        self.assertEqual(fresh.get('cache'), {'status': 'miss'})
        self.assertEqual(reused['cache'], {'status': 'hit', 'original': {
            'request_id': fresh['request_id'], 'execution': fresh['execution'],
        }})
        self.assertEqual([event['type'] for event in events], ['progress', 'final'])
        self.assertEqual(reused['execution']['generation_attempts'], [])
        for field in ('sources', 'summary', 'context'):
            self.assertEqual(reused[field], fresh[field])
        self.assertNotIn('request_id', reused)
        self.assertEqual(len(requests), 1)
        write.assert_called_once()
        self.assertEqual(write.call_args.kwargs['ex'], 600)
        stored, = entries.values()
        self.assertNotIn('run_record_path', stored)
        self.assertNotIn('"prompt"', stored)

    def allow_redis_connections(self, port):
        def connect_redis(sock, address):
            self.assertEqual(address, ('127.0.0.1', port))
            return SOCKET_CONNECT(sock, address)

        self.enterContext(patch.object(socket.socket, 'connect', new=connect_redis))

    def test_cache_outage_still_runs_summary_once(self):
        endpoint = self.enterContext(socket.socket())
        endpoint.bind(('127.0.0.1', 0))
        port = endpoint.getsockname()[1]
        self.allow_redis_connections(port)
        self.enterContext(patch.dict(os.environ, CONDUIT_REDIS_PORT=str(port), CONDUIT_CACHE_REVISION='outage',
                                     PGHOST='127.0.0.1', PGPORT='5433', PGDATABASE='conduit'))
        write = self.enterContext(patch.object(Redis, 'set'))
        requests = self.use_gemini(httpx.ByteStream(b''.join(self.frames(self.answer))))
        terminal = self.post_events(self.body)[-1]
        self.assertEqual(terminal['type'], 'final')
        self.assertEqual(terminal['result']['summary'], self.answer)
        self.assertEqual(terminal['result'].get('cache'), {'status': 'unavailable'})
        write.assert_not_called()
        self.assertEqual(len(requests), 1)

    def test_cache_write_failure_returns_computed_answer(self):
        _, _, write = self.enable_response_cache()
        write.side_effect = RedisError('write failed')
        requests = self.use_gemini(httpx.ByteStream(b''.join(self.frames(self.answer))))
        result = self.post_events(self.body)[-1]['result']
        self.assertEqual(result['summary'], self.answer)
        self.assertEqual(result.get('cache'), {'status': 'unavailable'})
        self.assertEqual(len(requests), 1)

    def test_invalid_redis_port_skips_cache_dependencies_and_runs_once(self):
        self.enable_response_cache()
        requests = self.use_gemini(httpx.ByteStream(b''.join(self.frames(self.answer))))
        with (
            patch.dict(os.environ, CONDUIT_REDIS_PORT='invalid'),
            patch.object(response_cache, '_deployment_files', wraps=response_cache._deployment_files) as dependencies,
        ):
            result = self.post_events(self.body)[-1]['result']
        self.assertEqual(result['cache'], {'status': 'unavailable'})
        self.assertEqual(result['summary'], self.answer)
        dependencies.assert_not_called()
        self.assertEqual(len(requests), 1)

    def test_changed_dependency_or_selection_misses_and_missing_revision_bypasses(self):
        self.enable_response_cache()
        requests = self.use_gemini(*(httpx.ByteStream(b''.join(self.frames(self.answer))) for _ in range(5)))
        bodies = (
            (self.body, 'test-v1', 'miss'),
            (dict(self.body, reference_date='2026-10-19'), 'test-v1', 'miss'),
            (self.body, 'test-v2', 'miss'),
            (self.body, '', 'bypassed'),
            (self.body, 'test-v2', 'hit'),
        )
        observed = []
        for body, revision, _ in bodies:
            with patch.dict(os.environ, CONDUIT_CACHE_REVISION=revision):
                observed.append(self.post_events(body)[-1]['result'].get('cache', {}).get('status'))
        self.assertEqual(observed, [expected for _, _, expected in bodies])
        self.assertEqual(len(requests), 4)

    def test_summary_cache_keeps_document_and_account_selections_isolated(self):
        self.enable_response_cache()
        variants = [('A1', 'D1'), ('A1', 'D2'), ('A2', 'D3')]
        answers = [
            dict(self.answer, facts=[{'text': f'Note for {document}.', 'citations': [f'{document}:p1']}])
            for _, document in variants
        ]
        requests = self.use_gemini(*(httpx.ByteStream(b''.join(self.frames(answer))) for answer in answers))
        for (account, document), answer in zip(variants, answers, strict=True):
            source = dict(self.source, account_id=account, document_id=document, citation_id=f'{document}:p1')
            body = dict(self.body, account_id=account, document_id=document)
            loaded = dict(document=source, account_id=account, passages=[source])
            with (
                patch.object(chat_workflow, 'document_header', return_value=(account, date(2026, 10, 1))),
                patch.object(workflow, 'load_document', return_value=loaded),
            ):
                results = [self.post_events(body)[-1]['result'] for _ in range(2)]
            self.assertEqual([result['cache']['status'] for result in results], ['miss', 'hit'])
            self.assertEqual(results[1]['sources'], [source])
            self.assertEqual(results[1]['summary'], answer)
        self.assertEqual(len(requests), 3)

    def test_code_data_and_model_changes_invalidate_the_cached_answer(self):
        self.enable_response_cache()
        requests = self.use_gemini(*(httpx.ByteStream(b''.join(self.frames(self.answer))) for _ in range(4)))
        code, (relational, corpus) = response_cache._deployment_files()
        candidates = [
            patch.object(response_cache, '_deployment_files', return_value=(code + '-changed', [relational, corpus])),
            patch.object(response_cache, '_deployment_files',
                         return_value=(code, [dict(relational, seed=43), dict(corpus, seed=43)])),
            patch.object(response_cache, 'GEMINI_MODEL', 'changed-model'),
        ]
        self.assertEqual(self.post_events(self.body)[-1]['result']['cache']['status'], 'miss')
        for change in candidates:
            with change:
                self.assertEqual(self.post_events(self.body)[-1]['result']['cache']['status'], 'miss')
        self.assertEqual(self.post_events(self.body)[-1]['result']['cache']['status'], 'hit')
        self.assertEqual(len(requests), 4)

    def test_sql_cache_keeps_ordered_follow_up_scope_and_exact_values(self):
        self.enable_response_cache()
        original = dict(sql='SELECT missing FROM accounts', row_meaning='One row per account.')
        revised = dict(original, sql='SELECT account_id, 15.00 AS amount FROM accounts')
        candidates = (original, revised, revised, revised)
        requests = self.use_gemini(*(httpx.ByteStream(b''.join(self.frames(item))) for item in candidates))
        answer = dict(outcome='success', columns=[{'name': 'account_id', 'type_oid': 25},
                                                 {'name': 'amount', 'type_oid': 1700}],
                      rows=[('A000001', Decimal('15.00'))], truncated=False)
        body = {'question': 'List those accounts', 'context': {'previous_question': 'List accounts',
                'result_scope': dict(kind='accounts', ids=['A000001', 'A000002'], complete=True)}}
        with patch.object(sql_workflow, 'execute_sql', side_effect=[
            dict(outcome='failure', reason='database_error', sqlstate='42703'), answer, answer, answer,
        ]):
            results = [self.post_events(body)[-1]['result'] for _ in range(2)]
            body['context']['result_scope']['ids'].reverse()
            results.append(self.post_events(body)[-1]['result'])
            body['context']['previous_question'] = 'Count accounts'
            results.append(self.post_events(body)[-1]['result'])
        self.assertEqual([result.get('cache', {}).get('status') for result in results], ['miss', 'hit', 'miss', 'miss'])
        fresh, reused = results[:2]
        self.assertEqual(reused['rows'], [['A000001', '15.00']])
        self.assertEqual(reused['context'], fresh['context'])
        self.assertEqual(len(reused['cache']['original']['execution']['generation_attempts']), 2)
        self.assertEqual(reused['execution']['generation_attempts'], [])
        self.assertEqual(len(requests), 4)

    def test_rag_hit_skips_query_embedding_and_requires_the_serving_index(self):
        self.enable_response_cache()
        answer = {'claims': self.answer['facts'], 'missing_evidence': 'No dates were given.'}
        requests = self.use_gemini(*(httpx.ByteStream(b''.join(self.frames(answer))) for _ in range(3)))
        query_embeddings = []

        def retrieve(question, *, metrics, **scope):
            query_embeddings.append(question)
            metrics.update(attempts=1, seconds=0.1)
            return dict(scope, outcome='retrieved', passages=[dict(self.source, distance=0.1)])

        body = dict(self.body, question='What evidence documents the export issue?')
        with patch('psycopg.connect') as postgres, patch.object(rag_workflow, 'retrieve_evidence', side_effect=retrieve):
            index_rows = postgres.return_value.__enter__.return_value.execute.return_value.fetchall
            index_rows.return_value = [(101, 'gemini-embedding-2', 'qa-v1', 'corpus-v2', 'source-1', 2400)]
            fresh = self.post_events(body)[-1]['result']
            self.assertEqual(fresh['outcome'], 'answer', fresh.get('reason'))
            reused = self.post_events(body)[-1]['result']
            index_rows.return_value = [(102, 'gemini-embedding-2', 'qa-v1', 'corpus-v2', 'source-1', 2400)]
            republished = self.post_events(body)[-1]['result']
            index_rows.return_value = []
            missing = self.post_events(body)[-1]['result']
        self.assertEqual([result.get('cache', {}).get('status') for result in (fresh, reused, republished, missing)],
                         ['miss', 'hit', 'miss', 'bypassed'])
        self.assertEqual(reused['answer'], answer)
        self.assertEqual(reused['execution']['embedding']['attempts'], 0)
        self.assertEqual(reused['cache']['original']['execution']['embedding']['attempts'], 1)
        self.assertEqual(len(query_embeddings), len(requests))
        self.assertEqual(len(requests), 3)

    def test_malformed_cache_entry_falls_back_and_evaluation_bypasses(self):
        _, read, write = self.enable_response_cache()
        read.side_effect = None
        read.return_value = '{"answer": {"outcome": "answer", "workflow": "summary"}}'
        requests = self.use_gemini(*(httpx.ByteStream(b''.join(self.frames(self.answer))) for _ in range(2)))
        current = self.post_events(self.body)[-1]['result']
        self.assertEqual(current.get('cache'), {'status': 'unavailable'})
        request = chat_workflow.ChatRequest(**self.body)
        bypassed = list(chat_workflow.stream_chat(request, RunControl(), bypass_cache=True))[-1]['result']
        self.assertEqual(bypassed['cache'], {'status': 'bypassed'})
        self.assertEqual(bypassed['summary'], self.answer)
        read.assert_called_once()
        write.assert_not_called()
        self.assertEqual(len(requests), 2)

    def test_cache_rejects_corrupt_citations_and_execution_metadata(self):
        entries, _, _ = self.enable_response_cache()
        requests = self.use_gemini(*(httpx.ByteStream(b''.join(self.frames(self.answer))) for _ in range(4)))
        self.assertEqual(self.post_events(self.body)[-1]['result']['cache']['status'], 'miss')
        key, = entries
        valid = entries[key]
        for part, field, value in (
            ('answer', 'sources', []),
            ('answer', 'sources', [dict(self.source, account_id='A2')]),
            ('original', 'execution', {'generation_attempts': [42]}),
        ):
            with self.subTest(field=field, value=value):
                damaged = json.loads(valid)
                damaged[part][field] = value
                entries[key] = json.dumps(damaged)
                result = self.post_events(self.body)[-1]['result']
                self.assertEqual(result['cache']['status'], 'unavailable')
                self.assertEqual(result['sources'], [self.source])
        self.assertEqual(len(requests), 4)

    def test_clarification_and_failed_answer_do_not_populate_cache(self):
        _, read, write = self.enable_response_cache()
        invalid = dict(self.answer, facts=[dict(text='Bad citation', citations=['D2:p1'])])
        requests = self.use_gemini(httpx.ByteStream(b''.join(self.frames(invalid))))
        clarification = self.post_events({'question': self.body['question']})[-1]['result']
        self.assertEqual(clarification['outcome'], 'clarification')
        self.assertEqual(clarification.get('cache'), {'status': 'bypassed'})
        read.assert_not_called()
        failed = self.post_events(self.body)[-1]['result']
        self.assertEqual(failed['outcome'], 'failure')
        self.assertEqual(failed.get('cache'), {'status': 'miss'})
        write.assert_not_called()
        self.assertEqual(len(requests), 1)

    @unittest.skipUnless(os.getenv('CONDUIT_TEST_REDIS_PORT'), 'Requires the local Redis service and seeded PostgreSQL.')
    def test_rag_cache_expires_with_real_redis_and_skips_provider_requests_on_hit(self):
        port = int(os.environ['CONDUIT_TEST_REDIS_PORT'])
        self.enterContext(patch.dict(os.environ, CONDUIT_REDIS_PORT=str(port), CONDUIT_CACHE_REVISION=uuid4().hex))
        self.allow_redis_connections(port)
        answer = {'claims': [{'text': 'The account recorded a reporting issue.', 'citations': ['D000001-N:p2']}],
                  'missing_evidence': None}
        requests = self.use_gemini(*(httpx.ByteStream(b''.join(self.frames(answer))) for _ in range(2)))
        embeddings = []

        def respond(request):
            embeddings.append(request)
            return httpx.Response(200, json={'embeddings': [{'values': [1.0] + [0.0] * 1535}]})

        def embedding_client():
            client = httpx.Client(transport=httpx.MockTransport(respond))
            return genai.Client(api_key='test-gemini-key', vertexai=False, http_options=HttpOptions(httpx_client=client))

        self.enterContext(patch.object(retrieval, 'create_embeddings', side_effect=embedding_client))
        body = {'question': 'What evidence describes the reporting issue?', 'account_id': 'A000001'}
        keys = []
        save = Redis.set

        def capture_key(client, key, value, **kwargs):
            keys.append(key)
            return save(client, key, value, **kwargs)

        with Redis(host='127.0.0.1', port=port, socket_timeout=1) as redis, patch.object(Redis, 'set', capture_key):
            fresh = self.post_events(body)[-1]['result']
            self.assertEqual(fresh['outcome'], 'answer', fresh.get('reason'))
            reused = self.post_events(body)[-1]['result']
            self.assertEqual([fresh['cache']['status'], reused['cache']['status']], ['miss', 'hit'])
            self.assertEqual(reused['answer'], answer)
            self.assertEqual(reused['sources'], fresh['sources'])
            self.assertEqual(reused['execution']['generation_attempts'], [])
            self.assertEqual(reused['execution']['embedding']['attempts'], 0)
            self.assertEqual(reused['cache']['original']['execution']['embedding']['attempts'], 1)
            self.assertEqual((len(requests), len(embeddings)), (1, 1))
            key, = keys
            self.assertTrue(590 <= redis.ttl(key) <= 600)
            self.assertTrue(redis.pexpire(key, 1))
            sleep(0.02)
            expired = self.post_events(body)[-1]['result']
            self.assertEqual(expired['cache']['status'], 'miss')
            self.assertEqual((len(requests), len(embeddings)), (2, 2))
            self.assertEqual(keys, [key, key])

    def test_summary_delta_arrives_during_generation_with_one_usage_record(self):
        first, last = self.frames(self.answer)
        allow_finish = Event()
        events = []

        class PausedStream(httpx.SyncByteStream):
            def __iter__(self):
                yield first
                if not allow_finish.wait(5):
                    raise AssertionError('The first delta did not reach the client.')
                yield last
                yield gemini_sse(None, output_tokens=7)

        requests = self.use_gemini(PausedStream())

        async def send(message, _):
            if message['type'] == 'http.response.start':
                self.assertEqual(message['status'], 200)
            elif message['body']:
                event = json.loads(message['body'])
                events.append(event)
                if event['type'] == 'delta':
                    allow_finish.set()

        client = TraceClient(api_url='http://127.0.0.1:1', api_key='test-key',
                             auto_batch_tracing=False, info={'version': 'test'})
        self.addCleanup(client.close)
        with (
            patch.dict(os.environ, LANGSMITH_TRACING='true', LANGSMITH_API_KEY='test-key'),
            patch('langsmith.run_trees.get_cached_client', return_value=client),
            patch.object(TraceClient, 'create_run') as create,
            patch.object(TraceClient, 'update_run'),
        ):
            asyncio.run(self.stream_chat(send))

        request, = requests
        self.assertTrue(request.url.path.endswith(':streamGenerateContent'))
        self.assertTrue(allow_finish.is_set())
        self.assertEqual(events[0], {'type': 'progress', 'stage': 'resolve_context'})
        self.assertEqual(''.join(e['text'] for e in events if e['type'] == 'delta'), json.dumps(self.answer))
        terminal, = [event for event in events if event['type'] in ('final', 'error')]
        self.assertEqual(events[-1], terminal)
        self.assertEqual(terminal['type'], 'final')
        result = terminal['result']
        self.assertEqual(result['sources'], [self.source])
        self.assertEqual(result['context']['previous_question'], self.body['question'])
        attempt, = result['execution']['generation_attempts']
        self.assertEqual(attempt['usage_metadata']['total_tokens'], 26)
        self.assertEqual(attempt['usage_metadata']['input_tokens'], 19)
        self.assertEqual(attempt['usage_metadata']['output_tokens'], 7)
        saved = json.loads((self.directory / (result['request_id'] + '.json')).read_text())
        trace, = [call.kwargs for call in create.call_args_list if call.kwargs['run_type'] == 'llm']
        self.assertEqual(str(trace['id']), saved['attempts'][0]['attempt_id'])
        self.assertEqual(attempt['attempt_id'], str(trace['id']))
        self.assertNotIn('prompt', attempt)
        self.assertNotIn('run_record_path', result)

    def test_partial_summary_is_discarded_after_validation_failure_or_timeout(self):
        class InterruptedStream(httpx.SyncByteStream):
            def __iter__(self):
                yield gemini_sse('{"facts":', output_tokens=2)
                raise httpx.ReadTimeout('private provider detail')

        invalid = dict(self.answer, facts=[dict(text='Bad citation', citations=['D2:p1'])])
        self.use_gemini(httpx.ByteStream(b''.join(self.frames(invalid))), InterruptedStream())
        for reason in ('invalid_summary', 'generation_timeout'):
            with self.subTest(reason=reason):
                events = self.post_events(self.body)
                self.assertTrue(any(e['type'] == 'delta' for e in events))
                terminal, = [e for e in events if e['type'] in ('final', 'error')]
                self.assertEqual(events[-1], terminal)
                self.assertEqual(terminal['type'], 'error')
                result = terminal['result']
                self.assertEqual((result['outcome'], result['reason']), ('failure', reason))
                self.assertTrue({'summary', 'sources'}.isdisjoint(result))
                self.assertNotIn('private provider detail', json.dumps(terminal))
                attempt, = result['execution']['generation_attempts']
                if reason == 'generation_timeout':
                    self.assertIsNone(attempt['usage_metadata'])

    def test_gemini_continuation_stops_after_one_http_request(self):
        text = json.dumps(self.answer)
        requests = self.use_gemini(
            httpx.ByteStream(gemini_sse(text[:-1], output_tokens=2, continuation=True)),
            httpx.ByteStream(gemini_sse(text[-1:], output_tokens=6, finish=True)),
        )
        terminal = self.post_events(self.body)[-1]
        self.assertEqual(len(requests), 1)
        self.assertEqual(terminal['type'], 'error')
        self.assertEqual(terminal['result']['reason'], 'invalid_summary')

    def test_rag_stream_keeps_embedding_metrics_separate(self):
        answer = {'claims': self.answer['facts'], 'missing_evidence': None}
        requests = self.use_gemini(httpx.ByteStream(b''.join(self.frames(answer))))
        uncited = dict(self.source, citation_id='D1:p2', passage_number=2, text='Uncited passage.', distance=0.2)

        def retrieve(_, *, metrics, **scope):
            metrics.update(attempts=1, seconds=0.1)
            return dict(scope, outcome='retrieved', passages=[dict(self.source, distance=0.1), uncited])

        with patch.object(rag_workflow, 'retrieve_evidence', side_effect=retrieve):
            events = self.post_events(dict(self.body, question='What evidence documents the export issue?'))
        terminal = events[-1]
        self.assertEqual(terminal['type'], 'final')
        result = terminal['result']
        self.assertEqual(result['answer'], answer)
        self.assertEqual([source['citation_id'] for source in result['sources']], ['D1:p1'])
        retrieval = result['execution']['retrieval']
        self.assertEqual(retrieval['reference_date'], '2026-10-20')
        self.assertGreaterEqual(retrieval['seconds'], 0)
        self.assertEqual(retrieval['sources'], [
            {key: source[key] for key in ('citation_id', 'account_id', 'title', 'source_date')}
            for source in (self.source, uncited)
        ])
        self.assertNotIn('Uncited passage.', json.dumps(terminal))
        self.assertNotIn('run_record_path', result)
        self.assertNotIn('prompt', result['execution'])
        self.assertEqual(result['execution']['embedding']['attempts'], 1)
        self.assertIsNone(result['execution']['embedding']['input_tokens'])
        self.assertEqual(len(requests), 1)
        self.assertEqual(len(result['execution']['generation_attempts']), 1)

    def test_sql_stream_preserves_integers_outside_javascript_safe_range(self):
        candidate = dict(sql='SELECT 9007199254740993::int8 FROM accounts', row_meaning='One row per account.')
        self.use_gemini(httpx.ByteStream(b''.join(self.frames(candidate))))
        values = (9007199254740993, -9007199254740993, 9007199254740991, False, None, Decimal('15.00'))
        columns = [{'name': 'value', 'type_oid': oid} for oid in (20, 20, 20, 16, 25, 1700)]
        read = dict(outcome='success', columns=columns, rows=[values], truncated=False)
        with patch.object(sql_workflow, 'execute_sql', return_value=read):
            terminal = self.post_events({'question': 'List accounts.'})[-1]
        self.assertEqual(terminal['type'], 'final')
        self.assertEqual(terminal['result']['columns'], columns)
        self.assertEqual(terminal['result']['rows'], [
            ['9007199254740993', '-9007199254740993', 9007199254740991, False, None, '15.00'],
        ])

    def test_sql_repair_only_emits_validated_rows_and_two_attempts(self):
        original = {'sql': 'SELECT missing FROM accounts', 'row_meaning': 'One row per account.'}
        revised = dict(original, sql='SELECT account_id, 15.00 AS amount, industry FROM accounts')
        requests = self.use_gemini(
            *(httpx.ByteStream(b''.join(self.frames(candidate))) for candidate in (original, revised)),
        )
        answer = dict(outcome='success', columns=[{'name': 'account_id'}, {'name': 'amount'}, {'name': 'industry'}],
                      rows=[('A000001', Decimal('15.00'), None)], truncated=False)
        with patch.object(sql_workflow, 'execute_sql', side_effect=[
            dict(outcome='failure', reason='database_error', sqlstate='42703'), answer,
        ]) as execute:
            events = self.post_events({'question': 'List accounts.'})
        self.assertEqual([call.args[0] for call in execute.call_args_list], [original['sql'], revised['sql']])
        self.assertEqual(len(requests), 2)
        self.assertEqual([e['stage'] for e in events if e['type'] == 'progress'],
                         ['resolve_context', 'generate_sql', 'execute_sql', 'repair_sql', 'execute_repaired_sql'])
        self.assertFalse(any(e['type'] == 'delta' for e in events))
        self.assertEqual(events[-1]['type'], 'final')
        result = events[-1]['result']
        self.assertEqual(result['rows'], [['A000001', '15.00', None]])
        self.assertEqual(result['sql'], revised['sql'])
        self.assertEqual(result['context']['result_scope'], {'kind': 'accounts', 'ids': ['A000001'], 'complete': True})
        self.assertEqual(len(result['execution']['generation_attempts']), 2)

    def test_invalid_request_and_routing_clarification_skip_inference(self):
        requests = self.use_gemini()
        response = self.client.post('/chat', json={'question': '   '})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json(), {'outcome': 'rejected', 'reason': 'invalid_request'})
        _, terminal = self.post_events({'question': 'Summarize this document.'})
        self.assertEqual(terminal['type'], 'final')
        self.assertEqual(terminal['result']['outcome'], 'clarification')
        self.assertEqual(terminal['result']['execution']['generation_attempts'], [])
        self.assertEqual(requests, [])

    def test_disconnect_during_sql_execution_skips_eligible_repair(self):
        started, release = Event(), Event()
        candidate = {'sql': 'SELECT missing FROM accounts', 'row_meaning': 'One row per account.'}
        requests = self.use_gemini(httpx.ByteStream(b''.join(self.frames(candidate))))
        outcome = dict(outcome='failure', reason='database_error', sqlstate='42703')

        def execute(*args, **kwargs):
            started.set()
            if not release.wait(5):
                raise AssertionError('The disconnect fixture did not release the executor.')
            return outcome

        request_drain = RunControl.request_drain

        def drain(control, reason):
            request_drain(control, reason)
            release.set()

        async def send(message, incoming):
            if message.get('body') and json.loads(message['body']).get('stage') == 'generate_sql':
                self.assertTrue(await asyncio.to_thread(started.wait, 3))
                incoming.put_nowait({'type': 'http.disconnect'})

        with (
            patch.object(sql_workflow, 'execute_sql', side_effect=execute) as execute_sql,
            patch.object(RunControl, 'request_drain', drain),
        ):
            asyncio.run(self.stream_chat(send, body={'question': 'List accounts.'}, asgi_spec='2.4'))
        self.assertEqual(execute_sql.call_count, 1)
        self.assertEqual(len(requests), 1)
        record_path, = self.directory.glob('*.json')
        record = json.loads(record_path.read_text())
        self.assertEqual(len(record['attempts']), 1)

    def test_stream_closes_its_handoff_on_the_event_loop(self):
        events = []
        close = MemoryObjectSendStream.close

        def close_on_loop(stream):
            asyncio.get_running_loop()
            close(stream)

        async def send(message, _):
            if message.get('body'):
                events.append(json.loads(message['body']))

        self.use_gemini(httpx.ByteStream(b''.join(self.frames(self.answer))))
        with patch.object(MemoryObjectSendStream, 'close', close_on_loop):
            asyncio.run(self.stream_chat(send), debug=True)
        self.assertEqual(events[-1]['type'], 'final')

    def test_disconnect_and_failed_send_hold_lock_until_provider_closes(self):
        for asgi_spec, failed_send in (('2.3', False), ('2.4', False), ('2.4', True)):
            with self.subTest(asgi_spec=asgi_spec, failed_send=failed_send), ExitStack() as stack:
                first, last = self.frames(self.answer)
                release, read_started, closed = Event(), Event(), Event()
                saw_delta = asyncio.Event()
                response_closed = asyncio.Event()
                validated = []

                class PausedStream(httpx.SyncByteStream):
                    def __iter__(self):
                        yield first
                        read_started.set()
                        if not release.wait(5):
                            raise AssertionError('The disconnect fixture did not release the read.')
                        yield last

                    def close(self):
                        closed.set()

                requests = self.use_gemini(PausedStream(), stack=stack)

                async def send(message, incoming):
                    if message['type'] == 'http.response.start':
                        self.assertEqual(message['status'], 200)
                    elif message['body'] and json.loads(message['body'])['type'] == 'delta':
                        self.assertTrue(await asyncio.to_thread(read_started.wait, 3))
                        saw_delta.set()
                        if failed_send:
                            raise OSError('Connection closed.')
                        incoming.put_nowait({'type': 'http.disconnect'})

                async def exercise():
                    async def run():
                        await self.stream_chat(send, asgi_spec=asgi_spec)
                        response_closed.set()

                    request = asyncio.create_task(run())
                    waiter = asyncio.create_task(saw_delta.wait())
                    try:
                        done, _ = await asyncio.wait(
                            {request, waiter},
                            timeout=3, return_when=asyncio.FIRST_COMPLETED,
                        )
                        if request in done:
                            await request
                        self.assertTrue(saw_delta.is_set())
                        async with httpx.AsyncClient(
                            transport=httpx.ASGITransport(app=api.app), base_url='http://test',
                        ) as client:
                            busy = await client.post('/summary', json=self.body)
                            self.assertEqual(busy.status_code, 503)
                        self.assertFalse(response_closed.is_set())
                        self.assertFalse(closed.is_set())
                    finally:
                        release.set()
                        waiter.cancel()
                        await request

                original = workflow.parse_summary

                def validate(*args):
                    validated.append(True)
                    return original(*args)

                with patch.object(workflow, 'parse_summary', side_effect=validate):
                    asyncio.run(exercise())
                self.assertTrue(closed.is_set())
                self.assertEqual(len(requests), 1)
                self.assertEqual(validated, [])
                self.assertEqual(self.post_events({'question': 'Summarize this document.'})[-1]['type'], 'final')
