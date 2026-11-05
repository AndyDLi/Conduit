import json
import os
import unittest
from unittest.mock import patch

import httpx
from ollama import Client
from langsmith import Client as TraceClient

from conduit import model


def completion(**changes):
    result = {
        'model': 'qwen3:4b-instruct-2507-q4_K_M',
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
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, {}, clear=True).start()
        patch('socket.socket.connect', side_effect=AssertionError('Unexpected network access.')).start()
        self.trace_client = TraceClient(
            api_url='http://127.0.0.1:1', api_key='test-key',
            auto_batch_tracing=False, info={'version': 'test'},
        )
        self.addCleanup(self.trace_client.close)
        patch('langsmith.run_trees.get_cached_client', return_value=self.trace_client).start()

        def respond(request):
            self.requests.append(request)
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

        def client(**kwargs):
            native = Client(**kwargs, transport=httpx.MockTransport(respond))
            self.addCleanup(native.close)
            return native

        patch('langchain_ollama.chat_models.Client', side_effect=client).start()

    def test_one_native_nonstream_request_preserves_usage_and_settings(self):
        response = model.call_model(model.create_model(), '  Keep these spaces.  ')
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        payload = json.loads(request.content)
        self.assertEqual(str(request.url), 'http://127.0.0.1:11434/api/chat')
        self.assertEqual(payload['model'], 'qwen3:4b-instruct-2507-q4_K_M')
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
        for prompt in ('', ' \n ', None, 42, 'x' * 2049, 'é' * 1025):
            with self.subTest(prompt_type=type(prompt).__name__), self.assertRaises(ValueError):
                model.call_model(native, prompt)
        self.assertEqual(self.requests, [])
        prompt = 'é' * 1024
        model.call_model(native, prompt)
        self.assertEqual(json.loads(self.requests[0].content)['messages'][0]['content'], prompt)

    def test_missing_runtime_counts_remain_unknown(self):
        body = completion()
        del body['prompt_eval_count']
        del body['eval_count']
        self.result = httpx.Response(200, json=body)
        response = model.call_model(model.create_model(), 'Hello')
        self.assertIsNone(response.usage_metadata)
        self.assertIsNone(response.response_metadata['prompt_eval_count'])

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
            with self.subTest(content_type=type(response.content).__name__):
                with patch.object(type(native), 'invoke', return_value=response):
                    with self.assertRaises(model.InvalidModelResponse) as raised:
                        model.call_model(native, 'Hello')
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
                with self.assertRaises(error_type):
                    model.call_model(model.create_model(), 'Hello')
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
                model.call_model(model.create_model(), 'Enabled tracing')
            created.assert_called_once()
            updated.assert_called_once()
            self.assertEqual(created.call_args.kwargs['run_type'], 'llm')
            self.assertEqual(created.call_args.kwargs['name'], 'ChatOllama')

    def test_requested_tracing_without_key_warns_and_stays_local(self):
        from langsmith import tracing_context

        os.environ['LANGSMITH_TRACING'] = 'true'
        client = self.trace_client
        with patch.object(TraceClient, 'create_run') as created, tracing_context(client=client):
            with self.assertWarnsRegex(UserWarning, 'key'):
                response = model.call_model(model.create_model(), 'Hello')
        self.assertTrue(response.content)
        created.assert_not_called()

    def test_cli_uses_the_same_call_and_outputs_native_json(self):
        from contextlib import redirect_stdout
        from io import StringIO

        output = StringIO()
        with redirect_stdout(output):
            status = model.main()
        self.assertEqual(status, 0)
        saved = json.loads(output.getvalue())
        self.assertEqual(saved['content'], 'Local inference is working.')
        self.assertEqual(saved['usage_metadata']['output_tokens'], 6)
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

    def test_trace_flush_failure_does_not_replace_the_local_answer(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from langsmith.utils import LangSmithConnectionError

        os.environ.update(LANGSMITH_TRACING='true', LANGSMITH_API_KEY='test-key')
        output = StringIO()
        with patch.object(TraceClient, 'create_run'), patch.object(TraceClient, 'update_run'):
            with patch.object(TraceClient, 'flush', side_effect=LangSmithConnectionError('private-detail')):
                with redirect_stdout(output), self.assertWarnsRegex(UserWarning, 'trace'):
                    status = model.main()
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output.getvalue())['content'], 'Local inference is working.')
        self.assertEqual(len(self.requests), 1)
