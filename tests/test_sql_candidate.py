import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from ollama import Client

from conduit.model import MAX_PROMPT_BYTES, MODEL


class SqlPromptTests(unittest.TestCase):
    def test_prompt_carries_selection_and_quarter_bounds_for_the_request_date(self):
        from conduit.sql_candidate import build_sql_prompt

        question = 'Which of this account’s contracts renew next quarter?'
        for reference_date, start, end in (
            ('2026-10-20', '2027-01-01', '2027-04-01'),
            ('2026-06-30', '2026-07-01', '2026-10-01'),
        ):
            with self.subTest(reference_date=reference_date):
                prompt = build_sql_prompt(question, 'A000001', reference_date)
                self.assertEqual(json.loads(prompt.split('\nACTUAL REQUEST:\n', 1)[1]), {
                    'question': question,
                    'account_id': 'A000001',
                    'reference_date': reference_date,
                    'next_quarter_start': start,
                    'next_quarter_end': end,
                })

    def test_complete_prompt_accepts_byte_limit_and_rejects_one_byte_more(self):
        from conduit.sql_candidate import MAX_SQL_INITIAL_PROMPT_BYTES, SqlPromptTooLong, build_sql_prompt

        reference_date = '2026-10-20'
        repair = {'failed_sql': 'SELECT missing FROM public.accounts', 'hint': 'Check the column.'}
        for cap, details in ((MAX_SQL_INITIAL_PROMPT_BYTES, None), (MAX_PROMPT_BYTES, repair)):
            with self.subTest(repair=details is not None):
                fixed_bytes = len(build_sql_prompt('x', None, reference_date, repair=details).encode('utf-8')) - 1
                pairs, extra = divmod(cap - fixed_bytes, 2)
                question = 'é' * pairs + 'x' * extra
                prompt = build_sql_prompt(question, None, reference_date, repair=details)
                self.assertEqual(len(prompt.encode('utf-8')), cap)
                self.assertEqual(json.loads(prompt.split('\nACTUAL REQUEST:\n', 1)[1])['question'], question)
                with self.assertRaises(SqlPromptTooLong):
                    build_sql_prompt(question + 'x', None, reference_date, repair=details)


class SqlCandidateTests(unittest.TestCase):
    def setUp(self):
        from conduit import sql_candidate

        self.sql_candidate = sql_candidate
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(patch.object(sql_candidate, 'RUN_DIRECTORY', Path(directory.name)))
        self.enterContext(patch.dict(os.environ, LANGSMITH_TRACING='false', LANGSMITH_API_KEY=''))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('Unexpected network access.')))
        self.requests = []

        def respond(request):
            self.requests.append(json.loads(request.content))
            return self.response

        def client(**kwargs):
            native = Client(**kwargs, transport=httpx.MockTransport(respond))
            self.addCleanup(native.close)
            return native

        self.enterContext(patch('langchain_ollama.chat_models.Client', side_effect=client))

    def completion(self, text, reason='stop'):
        return httpx.Response(200, json={
            'model': MODEL,
            'message': {'role': 'assistant', 'content': text},
            'done': True,
            'done_reason': reason,
            'prompt_eval_count': 850,
            'eval_count': 50,
        })

    def run_request(self, response, *, question='How many accounts are there?'):
        self.requests.clear()
        self.response = response
        result = self.sql_candidate.run_sql_candidate(question)
        record = json.loads(Path(result['run_record_path']).read_text(encoding='utf-8'))
        return result, record

    def test_candidate_and_clarification_are_distinct_recorded_outcomes(self):
        candidate = {
            'sql': 'SELECT COUNT(*) FROM public.accounts',
            'row_meaning': 'One row with the account count',
        }
        clarification = {
            'clarification': 'Do you mean individual contract value or total active account ACV?',
        }
        for outcome, fields, question in (
            ('candidate', candidate, 'How many accounts are there?'),
            ('clarification', clarification, 'Which customers have annual contracts above $50,000?'),
        ):
            with self.subTest(outcome=outcome):
                text = json.dumps(fields)
                result, record = self.run_request(self.completion(text), question=question)
                self.assertEqual(result['outcome'], outcome)
                result_fields = dict(sql=None, row_meaning=None, clarification=None)
                result_fields.update(fields)
                self.assertEqual({key: result[key] for key in result_fields}, result_fields)
                self.assertEqual(record['result']['outcome'], outcome)
                self.assertEqual(len(self.requests), 1)
                self.assertEqual(self.requests[0]['options']['num_predict'], 512)
                schema = self.requests[0]['format']
                variants = [schema['$defs'][branch['$ref'].rsplit('/', 1)[1]] for branch in schema['anyOf']]
                self.assertEqual(
                    {frozenset(variant['required']) for variant in variants},
                    {frozenset(candidate), frozenset(clarification)},
                )
                self.assertTrue(all(variant['additionalProperties'] is False for variant in variants))
                attempt, = record['attempts']
                self.assertEqual(attempt['response_text'], text)
                self.assertEqual(attempt['usage_metadata']['output_tokens'], 50)

    def test_malformed_or_incomplete_output_preserves_one_failed_attempt(self):
        candidate = {
            'sql': 'SELECT COUNT(*) FROM public.accounts',
            'row_meaning': 'One row with the account count',
        }
        for label, text, reason in (
            ('malformed JSON', '{', 'stop'),
            ('mixed outcome', json.dumps(dict(candidate, clarification='What scope?')), 'stop'),
            ('blank row meaning', json.dumps(dict(candidate, row_meaning=' ')), 'stop'),
            ('truncated response', json.dumps(candidate), 'length'),
        ):
            with self.subTest(label=label):
                result, record = self.run_request(self.completion(text, reason))
                self.assertEqual(result['outcome'], 'failure')
                self.assertIsNone(result.get('sql'))
                self.assertEqual(record['outcome'], 'failure')
                self.assertEqual(len(self.requests), 1)
                attempt, = record['attempts']
                self.assertEqual(attempt['response_text'], text)
                self.assertEqual(attempt['response_metadata']['done_reason'], reason)

    def test_invalid_provider_body_returns_one_recorded_failure(self):
        for body, error in ((b'\xff', 'UnicodeDecodeError'), (b'null', 'TypeError')):
            with self.subTest(error=error):
                result, record = self.run_request(httpx.Response(200, content=body))
                self.assertEqual(result['outcome'], 'failure')
                self.assertEqual(result['reason'], 'invalid_model_response')
                self.assertEqual(len(self.requests), 1)
                attempt, = record['attempts']
                self.assertEqual(attempt['error'], error)
                self.assertIsNone(attempt['usage_metadata'])

    def test_oversized_prompt_is_rejected_with_zero_attempts(self):
        result, record = self.run_request(self.completion('{}'), question='é' * 2000)
        self.assertEqual(result['outcome'], 'rejected')
        self.assertEqual(result['reason'], 'prompt_too_long')
        self.assertEqual(self.requests, [])
        self.assertEqual(record['attempts'], [])
