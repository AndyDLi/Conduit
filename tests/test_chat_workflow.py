from datetime import date
import os
from pathlib import Path
import unittest
from unittest.mock import patch


from conduit import chat_workflow
from eval.check_cases import load_inputs

ROOT = Path(__file__).resolve().parents[1]


class ChatWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LANGSMITH_TRACING='false'))
        self.runners = {}
        for name in ('sql', 'summary', 'rag'):
            self.runners[name] = self.enterContext(patch.object(
                chat_workflow, 'run_' + name, return_value=dict(workflow=name, outcome='answer'),
            ))
        self.header = self.enterContext(patch.object(
            chat_workflow, 'document_header', side_effect=lambda doc: ('A' + doc[1:7], date(2026, 10, 15)),
        ))

    def test_development_routes_and_controls(self):
        expected = (
            ['sql'] * 8 + ['summary'] * 3 + ['rag'] * 4
            + ['select_account', 'sql', 'select_document', 'prohibited', 'sql',
               'select_account', 'rag', 'incomplete_result_scope', 'sql']
        )
        for case, want in zip(load_inputs(ROOT, 'development'), expected, strict=True):
            with self.subTest(case=case['case_id']):
                for runner in self.runners.values():
                    runner.reset_mock()
                result = chat_workflow.run_chat(**case['input'])
                if want in self.runners:
                    self.assertEqual((result['outcome'], result['workflow']), ('answer', want))
                    self.assertEqual(sum(runner.call_count for runner in self.runners.values()), 1)
                else:
                    self.assertEqual(result['reason'], want)
                    self.assertEqual(sum(runner.call_count for runner in self.runners.values()), 0)

    def test_document_resolves_owner_and_switches_without_borrowing_old_scope(self):
        result = chat_workflow.run_chat('Summarize the selected document', document_id='D000001-N', context={
            'account_id': 'A000003', 'document_id': 'D000003-N', 'reference_date': '2026-10-16',
            'previous_question': 'Show accounts', 'result_scope': {
                'kind': 'accounts', 'ids': ['A000003'], 'complete': True,
            },
        })
        self.assertEqual(result['context'], {
            'account_id': 'A000001', 'document_id': 'D000001-N', 'reference_date': '2026-10-16',
            'previous_question': 'Summarize the selected document', 'result_scope': None,
        })
        self.assertEqual(self.runners['summary'].call_args.kwargs['account_id'], 'A000001')

    def test_scope_conflicts_and_unavailable_documents_do_not_dispatch(self):
        for kwargs, outcome, reason in (
            (dict(account_id='A000002'), 'clarification', 'account_document_conflict'),
            (dict(reference_date='2026-10-14'), 'insufficient_evidence', 'document_not_available'),
        ):
            with self.subTest(reason=reason):
                result = chat_workflow.run_chat('Summarize the selected document', document_id='D000001-N', **kwargs)
                self.assertEqual((result['outcome'], result['reason']), (outcome, reason))
                self.runners['summary'].assert_not_called()

    def test_reset_and_date_change_clear_retained_references(self):
        prior = dict(account_id='A000001', document_id=None, reference_date='2026-10-17',
                     previous_question='List contracts', result_scope={'kind': 'contracts',
                     'ids': ['C000001-1'], 'complete': True})
        changed = chat_workflow.run_chat('Which of those contracts renew?', context=prior, reference_date='2026-10-18')
        self.assertEqual(changed['reason'], 'select_result_scope')
        self.assertIsNone(changed['context']['result_scope'])
        self.assertEqual(changed['context']['reference_date'], '2026-10-18')

        reset = chat_workflow.run_chat('Show its open tickets', context=prior, reset=True)
        self.assertEqual(reset['reason'], 'select_account')
        self.assertIsNone(reset['context']['previous_question'])
        self.assertEqual(reset['context']['reference_date'], '2026-10-20')
        self.runners['sql'].assert_not_called()

    def test_explicit_account_switch_clears_scope_before_document_lookup_finishes(self):
        prior = dict(account_id='A000001', document_id='D000001-N', reference_date='2026-10-20',
                     previous_question='List contracts', result_scope={
                         'kind': 'contracts', 'ids': ['C000001-1'], 'complete': True,
                     })
        for header, reason in (
            (None, 'document_not_available'),
            (('A000001', date(2026, 10, 15)), 'account_document_conflict'),
        ):
            with self.subTest(reason=reason):
                self.header.side_effect = None
                self.header.return_value = header
                switched = chat_workflow.run_chat(
                    'Summarize the selected document', account_id='A000002', document_id='D000001-N', context=prior,
                )
                self.assertEqual(switched['reason'], reason)
                follow_up = chat_workflow.run_chat('Which shown contracts renew?', context=switched['context'])
                self.assertEqual((follow_up['outcome'], follow_up.get('reason')), ('clarification', 'select_result_scope'))
                self.assertEqual(switched['context']['account_id'], 'A000002')
                for key in ('document_id', 'previous_question', 'result_scope'):
                    self.assertIsNone(switched['context'][key])
                for runner in self.runners.values():
                    runner.assert_not_called()

    def test_mixed_intent_and_conflicting_textual_ids_need_clarification(self):
        for question, reason in (
            ('Count open tickets and explain the concerns in the account documents', 'narrow_request'),
            ('Show open tickets for A000003', 'account_conflict'),
        ):
            with self.subTest(reason=reason):
                result = chat_workflow.run_chat(question, account_id='A000001')
                self.assertEqual((result['outcome'], result['reason']), ('clarification', reason))
        for runner in self.runners.values():
            runner.assert_not_called()

    def test_narrative_subjects_can_mention_relational_entities(self):
        result = chat_workflow.run_chat('What concerns did they raise about renewing their contracts?',
                                       account_id='A000001')
        self.assertEqual((result['outcome'], result['workflow']), ('answer', 'rag'))

    def test_a_named_scope_or_unresolved_pronoun_cannot_use_the_wrong_account(self):
        retained = {'account_id': 'A000001', 'previous_question': 'Show the reporting concerns'}
        for question in ('What onboarding concerns has Delta raised?', 'Show onboarding concerns for Delta'):
            with self.subTest(question=question):
                named = chat_workflow.run_chat(question, context=retained)
                self.assertEqual(named.get('reason'), 'select_account')
        pronoun = chat_workflow.run_chat('How many open tickets do they have?')
        self.assertEqual(pronoun.get('reason'), 'select_account')
        for runner in self.runners.values():
            runner.assert_not_called()

    def test_clear_follow_up_uses_one_previous_question_as_background(self):
        prior = {'account_id': 'A000001', 'previous_question': 'What reporting concerns did they raise?'}
        result = chat_workflow.run_chat('And what about the timeline?', context=prior)
        self.assertEqual(result['workflow'], 'rag')
        self.assertEqual(self.runners['rag'].call_args.kwargs['previous_question'], prior['previous_question'])

    def test_invalid_context_cannot_enter_graph(self):
        prior = {'previous_question': 'x' * 2001, 'result_scope': None}
        result = chat_workflow.run_chat('List contracts', context=prior)
        self.assertEqual((result['outcome'], result['reason']), ('rejected', 'invalid_input'))
        for runner in self.runners.values():
            runner.assert_not_called()

    def test_shown_rows_use_only_retained_ids_and_disclose_the_limit(self):
        scope = {'kind': 'accounts', 'ids': ['A000001', 'A000002'], 'complete': False}
        prior = {'previous_question': 'List accounts', 'result_scope': scope}
        result = chat_workflow.run_chat('List open tickets for the shown accounts', context=prior)
        self.assertEqual(result['outcome'], 'answer')
        self.assertIn('2', result['scope_note'])
        self.assertEqual(self.runners['sql'].call_args.kwargs['context']['result_scope'], scope)

    def test_incomplete_rows_cannot_expand_to_all_references(self):
        prior = {'previous_question': 'List accounts', 'result_scope': {
            'kind': 'accounts', 'ids': ['A000001'], 'complete': False,
        }}
        for question in ('Which ones renew next quarter?', 'Count all of those accounts, including ones not shown'):
            with self.subTest(question=question):
                result = chat_workflow.run_chat(question, context=prior)
                self.assertEqual(result['reason'], 'incomplete_result_scope')
        self.runners['sql'].assert_not_called()

    def test_sql_scope_preserves_distinct_id_order_and_completeness(self):
        cases = (
            ([('A000003',), ('A000001',), ('A000003',)], False, ['A000003', 'A000001'], True),
            ([('A000003',)], True, ['A000003'], False),
            ([(f'A{n:06d}',) for n in range(1, 22)], False, [f'A{n:06d}' for n in range(1, 21)], False),
        )
        for rows, truncated, ids, complete in cases:
            with self.subTest(complete=complete, row_count=len(rows)):
                self.runners['sql'].return_value.update(
                    columns=[{'name': 'account_id'}], rows=rows, truncated=truncated,
                )
                result = chat_workflow.run_chat('List accounts by account ID')
                self.assertEqual(result['context']['result_scope'], {'kind': 'accounts', 'ids': ids,
                                                                    'complete': complete})

    def test_successful_aggregate_replaces_old_rows_but_failure_preserves_them(self):
        scope = {'kind': 'accounts', 'ids': ['A000001'], 'complete': True}
        prior = {'previous_question': 'List accounts', 'result_scope': scope}
        for outcome, want in (('failure', scope), ('answer', None)):
            with self.subTest(outcome=outcome):
                self.runners['sql'].return_value.update(
                    outcome=outcome, columns=[{'name': 'count'}], rows=[(1,)], truncated=False,
                )
                result = chat_workflow.run_chat('Count all accounts', context=prior)
                self.assertEqual(result['context']['result_scope'], want)
