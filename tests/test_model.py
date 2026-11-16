from contextlib import closing
import json
import os
import unittest
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage
from langgraph.errors import GraphDrained
from langgraph.runtime import RunControl
from langsmith import Client as TraceClient, tracing_context

from conduit import model
from conduit.run_record import RunRecord


def gemini_response(text, finish='stop', *, input_tokens=850, output_tokens=50):
    return httpx.Response(200, json={
        'candidates': [{
            'content': {'role': 'model', 'parts': [{'text': text}]},
            'finishReason': {'stop': 'STOP', 'length': 'MAX_TOKENS'}[finish],
        }],
        'usageMetadata': {'promptTokenCount': input_tokens, 'candidatesTokenCount': output_tokens,
                          'totalTokenCount': input_tokens + output_tokens},
    })


def gemini_model(respond, *, disable_streaming=True):
    return model._Gemini(
        model=model.GEMINI_MODEL, api_key='test-gemini-key', vertexai=False, max_retries=1,
        timeout=120, disable_streaming=disable_streaming, client_args={'transport': httpx.MockTransport(respond)},
    )


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LANGSMITH_TRACING='false', LANGSMITH_API_KEY=''))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('Unexpected network access.')))

    def test_generation_uses_hydrogen_low_thinking_and_keeps_prompt_and_schema(self):
        with patch.dict(os.environ, GEMINI_API_KEY='test-gemini-key'):
            native = model.create_model()
        self.addCleanup(native.client.close)
        self.assertEqual(native.model, 'gemini-4-hydrogen')
        self.assertEqual(native.thinking_level, 'low')
        self.assertEqual(native.max_retries, 1)

        sent = []

        def respond(request):
            sent.append(json.loads(request.content))
            return gemini_response('{"answer":"okay"}')

        schema = {'type': 'object', 'properties': {'answer': {'type': 'string'}}}
        prompt = '  Keep these spaces.  '
        response = model.call_model(gemini_model(respond), prompt, schema=schema)
        self.assertEqual(response.content, '{"answer":"okay"}')
        payload, = sent
        self.assertEqual(payload['contents'][0]['parts'][0]['text'], prompt)
        self.assertEqual(payload['generationConfig']['responseJsonSchema'], schema)

    def test_drained_model_stream_stops_before_its_next_read(self):
        reads = []

        class ObservedStream(httpx.SyncByteStream):
            def __iter__(self):
                for text in ('First', 'Second'):
                    reads.append(text)
                    yield b'data: ' + gemini_response(text).content + b'\n\n'

        response = httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, stream=ObservedStream())
        self.addCleanup(response.close)
        native = gemini_model(lambda _: response, disable_streaming=False)
        self.addCleanup(native.client.close)
        control = RunControl()
        with model.chat_model_streaming(control), closing(native.stream('Hello')) as stream:
            self.assertEqual(next(stream).text, 'First')
            control.request_drain('client_disconnected')
            with self.assertRaises(GraphDrained):
                next(stream)
        self.assertEqual(reads, ['First'])

    def test_rate_limit_stops_after_one_http_attempt_and_preserves_retry_after(self):
        calls = []

        def limited(request):
            calls.append(request.url.host)
            return httpx.Response(
                429, headers={'Retry-After': '15'},
                json={'error': {'code': 429, 'status': 'RESOURCE_EXHAUSTED', 'message': 'private details'}},
            )

        record = RunRecord('quota')
        with patch.object(model, 'create_model', return_value=gemini_model(limited)) as factory:
            with self.assertRaises(model.ProviderFailure) as raised:
                model.call_model(None, 'Hello', record=record)
        factory.assert_called_once_with()
        self.assertEqual(calls, ['generativelanguage.googleapis.com'])
        self.assertEqual(raised.exception.result('sql'), dict(
            outcome='failure', workflow='sql', reason='generation_rate_limited', retry_after=15,
        ))
        attempt, = record.data['attempts']
        self.assertEqual(attempt['error'], 'generation_rate_limited')
        self.assertIsNone(attempt['usage_metadata'])
        self.assertNotIn('private details', json.dumps(record.data))

    def test_quota_trace_has_one_attempt_id_and_sanitized_error(self):
        native = gemini_model(lambda _: httpx.Response(429, json={
            'error': {'code': 429, 'message': 'secret-provider-body'},
        }))
        client = TraceClient(api_url='http://127.0.0.1:1', api_key='test-trace-key',
                             auto_batch_tracing=False, info={'version': 'test'})
        self.addCleanup(client.close)
        record = RunRecord('quota-trace')
        with (
            patch.dict(os.environ, LANGSMITH_TRACING='true', LANGSMITH_API_KEY='test-trace-key'),
            patch('langsmith.run_trees.get_cached_client', return_value=client),
            patch.object(TraceClient, 'create_run') as create,
            patch.object(TraceClient, 'update_run') as update,
            tracing_context(client=client),
            self.assertRaisesRegex(model.ProviderFailure, 'generation_rate_limited'),
        ):
            model.call_model(native, 'Hello', record=record)
        span, = [call.kwargs for call in create.call_args_list if call.kwargs['run_type'] == 'llm']
        attempt, = record.data['attempts']
        self.assertEqual(str(span['id']), attempt['attempt_id'])
        for trace in (str(span), str(update.call_args_list)):
            self.assertNotIn('secret-provider-body', trace)
            self.assertNotIn('test-gemini-key', trace)


    def test_nonquota_errors_and_incomplete_output_remain_distinct(self):
        for status, expected in ((401, 'generation_authentication_failed'), (503, 'generation_provider_failed')):
            with self.subTest(status=status):
                native = gemini_model(lambda _: httpx.Response(status, json={'error': {'code': status}}))
                with patch.object(model, 'create_model', return_value=native) as factory:
                    with self.assertRaises(model.ProviderFailure) as raised:
                        model.call_model(None, 'Hello')
                    factory.assert_called_once_with()
                self.assertEqual(raised.exception.reason, expected)

        native = gemini_model(lambda _: gemini_response('Partial', finish='length'))
        with patch.object(model, 'create_model', return_value=native) as factory:
            with self.assertRaises(model.InvalidModelResponse):
                model.call_model(None, 'Hello')
            factory.assert_called_once_with()

    def test_daily_quota_is_distinct_when_gemini_reports_it(self):
        response = httpx.Response(429, json={'error': {'code': 429, 'details': [
            {'@type': 'type.googleapis.com/google.rpc.QuotaFailure',
             'violations': [{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]},
        ]}})
        calls = []

        def limited(request):
            calls.append(request.url.host)
            return response

        record = RunRecord('daily-quota')
        with patch.object(model, 'create_model', return_value=gemini_model(limited)) as factory:
            with self.assertRaises(model.ProviderFailure) as raised:
                model.call_model(None, 'Hello', record=record)
        factory.assert_called_once_with()
        self.assertEqual(calls, ['generativelanguage.googleapis.com'])
        self.assertEqual(raised.exception.reason, 'generation_daily_quota_exhausted')
        attempt, = record.data['attempts']
        self.assertEqual(attempt['error'], 'generation_daily_quota_exhausted')

    def test_gemini_retry_info_is_rounded_up_when_header_is_missing(self):
        response = httpx.Response(429, json={'error': {'code': 429, 'details': [
            {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '5.1s'},
        ]}})
        with self.assertRaises(model.ProviderFailure) as raised:
            model.call_model(gemini_model(lambda _: response), 'Hello')
        self.assertEqual(raised.exception.retry_after, 6)

    def test_quota_on_repair_leaves_no_third_attempt(self):
        calls = []
        responses = iter([
            gemini_response('First'), httpx.Response(429, json={'error': {'code': 429}}),
        ])

        def respond(request):
            calls.append(request)
            return next(responses)

        native = gemini_model(respond)
        record = RunRecord('repair')
        with patch.object(model, 'create_model', return_value=native) as factory:
            model.call_model(None, 'First', record=record)
            with self.assertRaisesRegex(model.ProviderFailure, 'generation_rate_limited'):
                model.call_model(None, 'Repair', record=record)
            with self.assertRaisesRegex(model.ProviderFailure, 'generation_budget_exhausted'):
                model.call_model(None, 'Third attempt', record=record)
        self.assertEqual(factory.call_count, 2)
        self.assertEqual(len(calls), 2)

    def test_prompt_limit_is_measured_in_bytes_before_model_construction(self):
        text = 'é' * (model.MAX_PROMPT_BYTES // 2)
        native = gemini_model(lambda _: gemini_response('Okay'))
        record = RunRecord('prompt')
        with patch.object(model, 'create_model', return_value=native) as factory:
            model.call_model(None, text, record=record)
            with self.assertRaisesRegex(ValueError, 'input limit'):
                model.call_model(None, text + 'x', record=record)
            factory.assert_called_once_with()
        self.assertEqual(record.data['attempts'][0]['prompt'], text)

    def test_attempt_keeps_missing_usage_unknown_and_ignores_extra_metadata(self):
        native = gemini_model(lambda _: self.fail('Unexpected HTTP request'))
        response = AIMessage(content='Okay', response_metadata={'finish_reason': 'STOP', 'private': 'test-secret'})
        record = RunRecord('missing-usage')
        with patch.object(type(native), 'invoke', return_value=response):
            model.call_model(native, 'Hello', record=record)
        attempt, = record.data['attempts']
        self.assertIsNone(attempt['usage_metadata'])
        self.assertEqual(attempt['response_metadata'], {'finish_reason': 'STOP'})
        self.assertNotIn('test-secret', json.dumps(record.data))
