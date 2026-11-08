import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from ollama import Client
from langsmith import Client as TraceClient

from conduit import model
from conduit.run_record import RunRecord


def completion(**changes):
    result = {
        'model': model.MODEL,
        'message': {'role': 'assistant', 'content': 'Local inference is working.'},
        'done': True,
        'done_reason': 'stop',
        'prompt_eval_count': 19,
        'eval_count': 6,
        'total_duration': 1000000,
    }
    result.update(changes)
    return result


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.result = httpx.Response(200, json=completion())
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run_directory = Path(temporary.name) / 'runs'
        self.enterContext(patch.object(model, 'RUN_DIRECTORY', self.run_directory, create=True))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('Unexpected network access.')))
        self.trace_client = TraceClient(
            api_url='http://127.0.0.1:1', api_key='test-key',
            auto_batch_tracing=False, info={'version': 'test'},
        )
        self.addCleanup(self.trace_client.close)
        self.enterContext(patch('langsmith.run_trees.get_cached_client', return_value=self.trace_client))

        def respond(request):
            self.requests.append(request)
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

        def client(**kwargs):
            native = Client(**kwargs, transport=httpx.MockTransport(respond))
            self.addCleanup(native.close)
            return native

        self.enterContext(patch('langchain_ollama.chat_models.Client', side_effect=client))

    def test_one_native_nonstream_request_preserves_usage_and_settings(self):
        record = RunRecord('model-smoke')
        response = model.call_model(model.create_model(), '  Keep these spaces.  ', record=record)
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        payload = json.loads(request.content)
        self.assertEqual(str(request.url), 'http://127.0.0.1:11434/api/chat')
        self.assertEqual(payload['model'], 'qwen3.5:4b-q4_K_M')
        self.assertIs(payload['think'], False)
        self.assertIs(record.data['attempts'][0]['settings']['reasoning'], False)
        self.assertIs(payload['stream'], False)
        self.assertEqual(payload['messages'][0]['content'], '  Keep these spaces.  ')
        self.assertEqual(payload['keep_alive'], '2m')
        for key, value in {
            'num_ctx': 4096, 'num_predict': 128, 'temperature': 0, 'seed': 42,
            'top_p': 0.8, 'top_k': 20, 'repeat_penalty': 1,
        }.items():
            self.assertEqual(payload['options'][key], value)
        self.assertEqual(request.extensions['timeout']['connect'], 3)
        self.assertEqual(request.extensions['timeout']['read'], 120)
        self.assertEqual(response.content, 'Local inference is working.')
        self.assertEqual(response.usage_metadata, {'input_tokens': 19, 'output_tokens': 6, 'total_tokens': 25})
        self.assertEqual(response.response_metadata['prompt_eval_count'], 19)
        self.assertEqual(response.response_metadata['total_duration'], 1000000)

    def test_invalid_inputs_never_reach_the_runtime_and_boundary_is_preserved(self):
        native = model.create_model()
        record = RunRecord('input-check')
        for prompt in ('', ' \n ', None, 42, 'x' * 4097, 'é' * 2049):
            with self.subTest(prompt_type=type(prompt).__name__), self.assertRaises(ValueError):
                model.call_model(native, prompt, record=record)
        self.assertEqual(record.data['attempts'], [])
        self.assertEqual(self.requests, [])
        for prompt in ('x' * 4096, 'é' * 2048):
            model.call_model(native, prompt)
            self.assertEqual(json.loads(self.requests[-1].content)['messages'][0]['content'], prompt)

    def test_missing_runtime_counts_remain_unknown(self):
        for missing in [('prompt_eval_count', 'eval_count'), ('eval_count',), ('prompt_eval_count',)]:
            body = completion()
            for key in missing:
                del body[key]
            self.result = httpx.Response(200, json=body)
            record = RunRecord('missing-usage')
            response = model.call_model(model.create_model(), 'Hello', record=record)
            self.assertIsNone(response.usage_metadata)
            attempt = record.data['attempts'][0]
            self.assertIsNone(attempt['usage_metadata'])
            for key in ['prompt_eval_count', 'eval_count']:
                self.assertEqual(attempt['response_metadata'][key], body.get(key))

    def test_invalid_completions_preserve_the_returned_message(self):
        from langchain_core.messages import AIMessage

        native = model.create_model()
        cases = [
            AIMessage(content='', response_metadata={'done': True, 'done_reason': 'stop'}),
            AIMessage(content=' ', response_metadata={'done': True, 'done_reason': 'stop'}),
            AIMessage(content=[{'type': 'text', 'text': 'A block'}],
                      response_metadata={'done': True, 'done_reason': 'stop'}),
            AIMessage(content='Partial', response_metadata={'done': False, 'done_reason': 'stop'}),
            AIMessage(content='Partial', response_metadata={'done': True, 'done_reason': 'length'}),
            AIMessage(content='Unconfirmed', response_metadata={}),
            AIMessage(content='Text', response_metadata={'done': True, 'done_reason': 'stop'},
                      tool_calls=[{'name': 'unexpected', 'args': {}, 'id': 'call-1'}]),
        ]
        for response in cases:
            response.usage_metadata = {'input_tokens': 19, 'output_tokens': 6, 'total_tokens': 25}
            record = RunRecord('completion-check')
            with self.subTest(content_type=type(response.content).__name__):
                with patch.object(type(native), 'invoke', return_value=response):
                    with self.assertRaises(model.InvalidModelResponse) as raised:
                        model.call_model(native, 'Hello', record=record)
                record.finish(raised.exception)
                self.assertEqual(record.data['outcome'], 'failure')
                self.assertEqual(record.data['attempts'][0]['usage_metadata']['output_tokens'], 6)
                self.assertIs(raised.exception.response, response)
                self.assertEqual(raised.exception.response.usage_metadata['output_tokens'], 6)

    def test_transport_and_native_payload_errors_are_not_retried(self):
        from ollama import ResponseError

        cases = [
            (httpx.Response(404, json={'error': 'model unavailable'}), ResponseError),
            (httpx.Response(200, text='not json'), ValueError),
            (httpx.Response(200, json={'done': True}), ValueError),
            (httpx.ReadTimeout('private-provider-detail'), httpx.ReadTimeout),
            (httpx.ConnectError('private-provider-detail'), ConnectionError),
        ]
        for reply, error_type in cases:
            with self.subTest(reply_type=type(reply).__name__):
                self.requests.clear()
                self.result = reply
                record = RunRecord('transport-check')
                with self.assertRaises(error_type) as raised:
                    model.call_model(model.create_model(), 'Hello', record=record)
                record.finish(raised.exception)
                attempt = record.data['attempts'][0]
                self.assertEqual(attempt['error'], type(raised.exception).__name__)
                self.assertIsNone(attempt['usage_metadata'])
                self.assertNotIn('private-provider-detail', json.dumps(record.data))
                self.assertEqual(len(self.requests), 1)

    def test_native_tracing_is_explicit_and_records_one_model_attempt(self):
        from langsmith import tracing_context

        client = self.trace_client
        with patch.object(TraceClient, 'create_run') as created, patch.object(TraceClient, 'update_run') as updated:
            with tracing_context(client=client, enabled=True):
                model.call_model(model.create_model(), 'Disabled tracing')
            created.assert_not_called()
            os.environ.update(LANGSMITH_TRACING='true', LANGSMITH_API_KEY='test-key')
            with tracing_context(client=client):
                record = RunRecord('trace-check')
                model.call_model(model.create_model(), 'Enabled tracing', record=record)
            created.assert_called_once()
            updated.assert_called_once()
            self.assertEqual(created.call_args.kwargs['run_type'], 'llm')
            self.assertEqual(created.call_args.kwargs['name'], 'ChatOllama')
            attempt = record.data['attempts'][0]
            self.assertEqual(str(created.call_args.kwargs['id']), attempt['attempt_id'])
            self.assertEqual(updated.call_args.kwargs['extra']['metadata']['request_id'], record.data['request_id'])

    def test_requested_tracing_without_key_warns_and_stays_local(self):
        from langsmith import tracing_context

        os.environ['LANGSMITH_TRACING'] = 'true'
        client = self.trace_client
        with patch.object(TraceClient, 'create_run') as created, tracing_context(client=client):
            with self.assertWarnsRegex(UserWarning, 'key'):
                record = RunRecord('missing-key')
                response = model.call_model(model.create_model(), 'Hello', record=record)
        self.assertEqual(record.data['tracing'], 'missing_key')
        self.assertTrue(response.content)
        created.assert_not_called()

    def test_cli_uses_the_same_call_and_outputs_native_json(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        output = StringIO()
        errors = StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            status = model.main()
        self.assertEqual(status, 0)
        saved = json.loads(output.getvalue())
        self.assertEqual(saved['content'], 'Local inference is working.')
        self.assertEqual(saved['usage_metadata']['output_tokens'], 6)
        files = list(self.run_directory.glob('*.json'))
        self.assertEqual(len(files), 1)
        local = json.loads(files[0].read_text())
        self.assertEqual(local['outcome'], 'success')
        self.assertEqual(local['attempts'][0]['response_text'], saved['content'])
        self.assertIn(str(files[0]), errors.getvalue())
        self.assertEqual(len(self.requests), 1)

    def test_cli_errors_are_clear_and_do_not_dump_provider_details(self):
        from contextlib import redirect_stderr
        from io import StringIO

        for reply, text in [
            (httpx.ReadTimeout('private-provider-detail'), 'timed out'),
            (httpx.ConnectError('private-provider-detail'), 'unavailable'),
            (httpx.Response(404, json={'error': 'private-provider-detail'}), 'unavailable'),
            (httpx.Response(200, text='private-provider-detail'), 'invalid'),
            (httpx.Response(200, json=completion(done_reason='length')), 'incomplete'),
        ]:
            with self.subTest(expected=text):
                self.result = reply
                error = StringIO()
                with redirect_stderr(error):
                    status = model.main()
                self.assertEqual(status, 1)
                self.assertIn(text, error.getvalue())
                self.assertNotIn('private-provider-detail', error.getvalue())
                files = sorted(self.run_directory.glob('*.json'), key=lambda path: path.stat().st_mtime_ns)
                local = json.loads(files[-1].read_text())
                self.assertEqual(local['outcome'], 'failure')
                self.assertEqual(len(local['attempts']), 1)
                self.assertNotIn('private-provider-detail', files[-1].read_text())

    def test_trace_flush_failure_does_not_replace_the_local_answer(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from langsmith.utils import LangSmithConnectionError

        os.environ.update(LANGSMITH_TRACING='true', LANGSMITH_API_KEY='test-key')
        output = StringIO()
        with patch.object(TraceClient, 'create_run'), patch.object(TraceClient, 'update_run'):
            with patch.object(TraceClient, 'flush', side_effect=LangSmithConnectionError('private-detail')):
                with redirect_stdout(output), redirect_stderr(StringIO()), self.assertWarnsRegex(UserWarning, 'trace'):
                    status = model.main()
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output.getvalue())['content'], 'Local inference is working.')
        self.assertEqual(len(self.requests), 1)

    def test_recorded_call_has_separate_request_and_model_clocks(self):
        with patch('conduit.run_record.perf_counter', side_effect=[10, 20]):
            record = RunRecord('model-smoke')
            with patch('conduit.model.perf_counter', side_effect=[12, 15], create=True):
                response = model.call_model(model.create_model(), '  Hello  ', record=record)
            record.finish()
        attempt = record.data['attempts'][0]
        self.assertEqual(record.data['request_seconds'], 10)
        self.assertEqual(attempt['model_seconds'], 3)
        self.assertEqual(attempt['prompt'], '  Hello  ')
        self.assertEqual(attempt['response_text'], response.content)
        self.assertEqual(attempt['response_metadata']['total_duration'], 1000000)
        self.assertEqual(attempt['usage_metadata'], {'input_tokens': 19, 'output_tokens': 6, 'total_tokens': 25})
        self.assertEqual(attempt['settings']['num_ctx'], 4096)
        self.assertEqual(len(self.requests), 1)

    def test_finished_record_cannot_start_another_model_call(self):
        record = RunRecord('finished')
        record.finish()
        with self.assertRaisesRegex(RuntimeError, 'finished'):
            model.call_model(model.create_model(), 'Hello', record=record)
        self.assertEqual(self.requests, [])

    def test_native_and_normalized_usage_disagreement_is_preserved(self):
        from langchain_core.messages import AIMessage

        response = AIMessage(
            content='Hello', response_metadata={'done': True, 'done_reason': 'stop', 'prompt_eval_count': 11},
            usage_metadata={'input_tokens': 19, 'output_tokens': 6, 'total_tokens': 25},
        )
        response.response_metadata['private'] = 'private-key'
        record = RunRecord('disagreement')
        native = model.create_model()
        with patch.object(type(native), 'invoke', return_value=response):
            model.call_model(native, 'Hello', record=record)
        attempt = record.data['attempts'][0]
        self.assertEqual(attempt['response_metadata']['prompt_eval_count'], 11)
        self.assertEqual(attempt['usage_metadata']['input_tokens'], 19)
        self.assertNotIn('private-key', json.dumps(record.data))

    def test_cli_save_failure_is_visible_without_losing_answer_or_original_error(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        for result, diagnostic in [(httpx.Response(200, json=completion()), None),
                                   (httpx.ReadTimeout('private-detail'), 'timed out')]:
            self.requests.clear()
            self.result = result
            output, errors = StringIO(), StringIO()
            with patch.object(RunRecord, 'save', side_effect=OSError('private-filesystem-detail')):
                with redirect_stdout(output), redirect_stderr(errors):
                    status = model.main()
            self.assertEqual(status, 1)
            self.assertIn('record', errors.getvalue())
            self.assertNotIn('private-', errors.getvalue())
            if diagnostic is None:
                self.assertEqual(json.loads(output.getvalue())['content'], 'Local inference is working.')
            else:
                self.assertIn(diagnostic, errors.getvalue())
            self.assertEqual(len(self.requests), 1)

    def test_native_trace_connection_and_quota_failures_preserve_local_execution(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        import logging
        import requests
        from langsmith import tracing_context

        os.environ.update(LANGSMITH_TRACING='true', LANGSMITH_API_KEY='private-key', PGPASSWORD='private-password')
        for delivery in ['connection', 'quota']:
            for model_fails in [False, True]:
                with self.subTest(delivery=delivery, model_fails=model_fails):
                    trace_requests = []
                    self.requests.clear()
                    self.result = httpx.ReadTimeout('private-provider-detail') if model_fails else httpx.Response(
                        200, json=completion(),
                    )
                    before = set(self.run_directory.glob('*.json'))

                    def trace_request(method, url, **kwargs):
                        trace_requests.append((method, url))
                        if delivery == 'connection':
                            raise requests.ConnectionError('private-trace-detail')
                        response = requests.Response()
                        response.status_code = 429
                        response._content = b'{"detail":"simulated quota"}'
                        response.url = url
                        response.request = requests.Request(method, url).prepare()
                        return response

                    with patch.object(type(self.trace_client.session), 'request', side_effect=trace_request):
                        with patch.object(logging.Logger, 'handle'), tracing_context(client=self.trace_client):
                            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                                status = model.main()
                    self.assertEqual(status, 1 if model_fails else 0)
                    self.assertEqual(len(self.requests), 1)
                    self.assertEqual([method for method, _ in trace_requests], ['POST', 'PATCH'])
                    files = set(self.run_directory.glob('*.json')) - before
                    self.assertEqual(len(files), 1)
                    saved_text = files.pop().read_text()
                    saved = json.loads(saved_text)
                    self.assertEqual(saved['outcome'], 'failure' if model_fails else 'success')
                    self.assertEqual(saved['tracing'], 'requested')
                    self.assertEqual(len(saved['attempts']), 1)
                    self.assertNotIn('private-', saved_text)
