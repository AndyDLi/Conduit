import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import UUID

import httpx
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from langsmith import Client as TraceClient
from ollama import Client as OllamaClient

from conduit import rag_workflow


QUESTION = 'Was the export issue fixed, and when was access restored?'
CLAIM = {'text': 'The export issue was fixed on October 9.', 'citations': ['D1:p1']}
ANSWER = {'claims': [CLAIM], 'missing_evidence': 'The sources give no date for restored access.'}
INVOKE_MODEL = ChatOllama.invoke


class RagWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LANGSMITH_TRACING='false', LANGSMITH_API_KEY=''))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('Unexpected network access.')))
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(rag_workflow, 'RUN_DIRECTORY', Path(directory)))
        self.invoke = self.enterContext(patch.object(ChatOllama, 'invoke', autospec=True))
        self.retrieve = self.enterContext(patch.object(rag_workflow, 'retrieve_evidence', autospec=True))
        self.retrieve.return_value = {
            'outcome': 'retrieved', 'account_id': 'A1', 'document_id': 'D1', 'reference_date': '2026-10-19',
            'passages': [
                {
                    'account_id': 'A1', 'document_id': 'D1', 'title': 'Support update',
                    'source_date': '2026-10-12', 'passage_number': 1, 'citation_id': 'D1:p1',
                    'text': 'The export issue was fixed on October 9.', 'distance': 0.27,
                },
                {
                    'account_id': 'A1', 'document_id': 'D1', 'title': 'Support update',
                    'source_date': '2026-10-12', 'passage_number': 2, 'citation_id': 'D1:p2',
                    'text': 'The team ordered lunch.', 'distance': 0.85,
                },
            ],
        }
        self.invoke.return_value = self.completion(json.dumps(ANSWER))

    def completion(self, content, done_reason='stop'):
        return AIMessage(
            content=content, response_metadata={'done': True, 'done_reason': done_reason},
            usage_metadata={'input_tokens': 350, 'output_tokens': 50, 'total_tokens': 400},
        )

    def run_rag(self, question=QUESTION):
        return rag_workflow.run_rag(question, document_id='D1', reference_date='2026-10-19')

    def saved(self, result):
        self.assertIsNone(result['record_error'])
        path = Path(result['run_record_path'])
        self.assertEqual(path.stem, result['request_id'])
        return json.loads(path.read_text(encoding='utf-8'))

    def test_partial_answer_returns_only_original_cited_excerpts_and_resolved_scope(self):
        result = self.run_rag()

        self.assertEqual((result['workflow'], result['outcome']), ('rag', 'answer'))
        self.assertEqual((result['account_id'], result['document_id'], result['reference_date']),
                         ('A1', 'D1', '2026-10-19'))
        self.assertEqual(result['answer'], ANSWER)
        source, = result['sources']
        self.assertEqual((source['citation_id'], source['title'], source['source_date'], source['text']),
                         ('D1:p1', 'Support update', '2026-10-12', 'The export issue was fixed on October 9.'))
        self.retrieve.assert_called_once_with(QUESTION, account_id=None, document_id='D1', reference_date='2026-10-19')
        self.invoke.assert_called_once()
        record = self.saved(result)
        self.assertEqual(record['tracing'], 'disabled')
        self.assertEqual(record['result']['answer'], ANSWER)
        self.assertEqual(record['retrieval']['outcome'], 'retrieved')
        self.assertGreaterEqual(record['retrieval']['seconds'], 0)
        attempt, = record['attempts']
        for text in (QUESTION, 'D1:p1', 'D1:p2', '2026-10-12', 'The team ordered lunch.'):
            self.assertIn(text, attempt['prompt'])
        self.assertEqual(attempt['usage_metadata']['total_tokens'], 400)

    def test_retrieval_outcomes_keep_their_reason_and_skip_generation(self):
        for outcome, reason in (
            ('clarification', 'account_document_conflict'),
            ('insufficient_evidence', 'no_eligible_passages'),
            ('rejected', 'question_too_long'),
            ('failure', 'index_incomplete_or_incompatible'),
        ):
            with self.subTest(outcome=outcome):
                self.retrieve.return_value = dict(outcome=outcome, reason=reason, passages=[])
                result = self.run_rag()

                self.assertEqual((result['outcome'], result['reason']), (outcome, reason))
                self.assertIsNone(result['answer'])
                self.assertEqual(result['sources'], [])
                record = self.saved(result)
                self.assertEqual(record['attempts'], [])
                self.assertEqual(record['outcome'], 'failure' if outcome == 'failure' else 'success')
        self.invoke.assert_not_called()

    def test_prompt_overflow_stops_without_trimming_or_generating(self):
        passage = self.retrieve.return_value['passages'][0]
        self.retrieve.return_value['passages'] = [dict(passage, text='é' * 1600)]

        result = self.run_rag()

        self.assertEqual((result['outcome'], result['reason']), ('rejected', 'prompt_too_long'))
        self.assertEqual(self.saved(result)['attempts'], [])
        self.invoke.assert_not_called()

    def test_valid_abstention_with_passages_produces_no_answer_or_sources(self):
        self.invoke.return_value = self.completion(json.dumps({'claims': [], 'missing_evidence': 'No audit found.'}))

        result = self.run_rag('What was the result of the security audit?')

        self.assertEqual((result['outcome'], result['reason']), ('insufficient_evidence', 'no_supported_answer'))
        self.assertIsNone(result['answer'])
        self.assertEqual(result['sources'], [])
        self.assertEqual(len(self.saved(result)['attempts']), 1)
        self.invoke.assert_called_once()

    def test_invalid_or_out_of_scope_output_fails_without_partial_claims(self):
        wrong_citation = dict(CLAIM, citations=['D2:p1'])
        uncited = dict(CLAIM, citations=[])
        for content, done_reason in (
            (json.dumps(dict(ANSWER, claims=[CLAIM, wrong_citation])), 'stop'),
            (json.dumps(dict(ANSWER, claims=[uncited])), 'stop'),
            ('{', 'stop'),
            (json.dumps(ANSWER), 'length'),
        ):
            with self.subTest(content=content, done_reason=done_reason):
                self.invoke.return_value = self.completion(content, done_reason)

                result = self.run_rag()

                self.assertEqual((result['outcome'], result['reason']), ('failure', 'invalid_model_response'))
                self.assertIsNone(result['answer'])
                self.assertEqual(result['sources'], [])
                record = self.saved(result)
                self.assertEqual(record['outcome'], 'failure')
                attempt, = record['attempts']
                self.assertTrue(attempt['error'])

    def test_transport_failure_is_recorded_once_and_exposes_only_safe_reason(self):
        self.invoke.side_effect = httpx.ReadTimeout('private transport details')

        result = self.run_rag()

        self.assertEqual((result['outcome'], result['reason']), ('failure', 'ReadTimeout'))
        self.assertIsNone(result['answer'])
        record = self.saved(result)
        attempt, = record['attempts']
        self.assertEqual((record['error'], attempt['error']), ('ReadTimeout', 'ReadTimeout'))
        self.assertNotIn('private transport details', json.dumps(record))
        self.invoke.assert_called_once()

    def use_ollama_response(self, response):
        def create_client(**kwargs):
            client = OllamaClient(**kwargs, transport=httpx.MockTransport(lambda _: response))
            self.addCleanup(client.close)
            return client

        self.invoke.side_effect = INVOKE_MODEL
        self.enterContext(patch('langchain_ollama.chat_models.Client', side_effect=create_client))

    def test_invalid_runtime_body_returns_one_recorded_failure(self):
        for body, error_type in ((b'{', 'JSONDecodeError'), (b'\xff', 'UnicodeDecodeError'), (b'null', 'TypeError')):
            with self.subTest(error_type=error_type):
                self.use_ollama_response(httpx.Response(200, content=body))

                result = self.run_rag()

                self.assertEqual((result['outcome'], result['reason']), ('failure', 'invalid_model_response'))
                self.assertIsNone(result['answer'])
                record = self.saved(result)
                attempt, = record['attempts']
                self.assertEqual((record['error'], attempt['error']), (error_type, error_type))

    def test_trace_links_the_one_model_attempt_and_excludes_invalid_inputs(self):
        self.use_ollama_response(httpx.Response(200, json={
            'model': 'local-test-model', 'message': {'role': 'assistant', 'content': json.dumps(ANSWER)},
            'done': True, 'done_reason': 'stop', 'prompt_eval_count': 350, 'eval_count': 50,
        }))
        trace_client = TraceClient(api_url='http://127.0.0.1:1', api_key='test-key',
                                   auto_batch_tracing=False, info={'version': 'test'})
        self.addCleanup(trace_client.close)
        spans = []
        with (
            patch.dict(os.environ, LANGSMITH_TRACING='true', LANGSMITH_API_KEY='test-key'),
            patch('langsmith.run_trees.get_cached_client', return_value=trace_client),
            patch.object(TraceClient, 'create_run', side_effect=lambda **span: spans.append(span)),
            patch.object(TraceClient, 'update_run'),
        ):
            invalid = self.run_rag('private-\x00input')
            invalid_unicode = self.run_rag('private-\ud800-input')
            result = self.run_rag()

        self.assertEqual((invalid['outcome'], invalid['reason']), ('rejected', 'invalid_input'))
        self.assertEqual((invalid_unicode['outcome'], invalid_unicode['reason']), ('rejected', 'invalid_input'))
        self.assertNotIn('input', self.saved(invalid_unicode))
        self.assertNotIn('input', self.saved(invalid))
        self.retrieve.assert_called_once()
        self.assertEqual(result['outcome'], 'answer')
        record = self.saved(result)
        self.assertEqual(record['tracing'], 'requested')
        request_id = UUID(record['request_id'])
        self.assertEqual({span['id'] for span in spans if span.get('parent_run_id') is None}, {request_id})
        llm_span, = [span for span in spans if span['run_type'] == 'llm']
        attempt, = record['attempts']
        self.assertEqual(llm_span['id'], UUID(attempt['attempt_id']))
        parent = next(span for span in spans if span['id'] == llm_span['parent_run_id'])
        self.assertEqual(parent['parent_run_id'], request_id)
