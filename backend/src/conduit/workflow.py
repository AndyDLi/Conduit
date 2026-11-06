"""Load selected document evidence for the summary workflow."""

import argparse
from datetime import date
import json
import os
import sys
from uuid import UUID
import warnings

import psycopg
from httpx import HTTPError
from langchain_core.tracers.langchain import get_client
from langsmith import tracing_context
from langsmith.utils import LangSmithError
from ollama import ResponseError
from pydantic import ValidationError
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from .corpus.generate import MAX_CHARACTERS
from .db.connection import connect
from .model import MAX_PROMPT_BYTES, RUN_DIRECTORY, InvalidModelResponse, call_model, create_model
from .run_record import RunRecord
from .seed.generate import REFERENCE_DATE
from .summary import InvalidSummary, Summary, build_prompt, parse_summary


class _DocumentConnectionError(RuntimeError):
    pass


def _terminal_result(outcome: str, reason: str) -> dict:
    return {'result': {'workflow': 'summary', 'outcome': outcome, 'reason': reason,
                       'summary': None, 'sources': []}}


def load_document(state: dict) -> dict:
    # load the selected document if available
    document_id = state.get('document_id')
    if document_id is None or not document_id.strip():
        return _terminal_result('clarification', 'select_document')
    reference_date = date.fromisoformat(state['reference_date'])

    # load the document header and passages from the database based on the document_id and reference_date
    try:
        connection = connect()
    except RuntimeError as error:
        raise _DocumentConnectionError(str(error)) from error
    with connection:
        with connection.transaction():
            connection.execute('SET TRANSACTION READ ONLY')
            connection.execute("SET LOCAL statement_timeout = '2s'")
            connection.execute("SET LOCAL lock_timeout = '2s'")

            header = connection.execute(
                'SELECT account_id, title, source_date FROM public.documents WHERE document_id = %s',
                (document_id,),
            ).fetchone()
            if header is None:
                return _terminal_result('insufficient_evidence', 'document_not_available')

            account_id, title, source_date = header
            if state.get('account_id') not in (None, account_id):
                return _terminal_result('clarification', 'account_document_conflict')
            if source_date > reference_date:
                return _terminal_result('insufficient_evidence', 'document_not_available')

            # load the passages for the document
            rows = connection.execute("""
                SELECT p.passage_number, p.text
                FROM public.document_passages AS p
                JOIN public.documents AS d USING (document_id)
                WHERE d.document_id = %s AND d.account_id = %s AND d.source_date <= %s
                ORDER BY p.passage_number
            """, (document_id, account_id, reference_date)).fetchall()

    if not rows:
        return _terminal_result('insufficient_evidence', 'document_not_available')
    if len('\n\n'.join(text for _, text in rows)) > MAX_CHARACTERS:
        return _terminal_result('rejected', 'document_too_long')

    # prepare the document and passages for the summary workflow
    document = {'document_id': document_id, 'account_id': account_id,
                'title': title, 'source_date': source_date.isoformat()}
    passages = [dict(document, citation_id=f'{document_id}:p{number}', text=text) for number, text in rows]
    return {'account_id': account_id, 'document': document, 'passages': passages}


class SummaryState(TypedDict, total=False):
    question: str
    document_id: str | None
    account_id: str | None
    reference_date: str
    document: dict
    passages: list[dict]
    prompt: str
    response_text: str
    result: dict


def build_summary_graph(model: ChatOllama, record: RunRecord):
    def load(state: SummaryState) -> dict:
        loaded = load_document(state)
        if 'result' not in loaded:
            prompt = build_prompt(state['question'], loaded['document'], loaded['passages'], state['reference_date'])
            if len(prompt.encode('utf-8')) > MAX_PROMPT_BYTES:
                return _terminal_result('rejected', 'prompt_too_long')
            loaded['prompt'] = prompt
        return loaded

    def generate(state: SummaryState) -> dict:
        return {'response_text': call_model(model, state['prompt'], record=record).content}

    def validate(state: SummaryState) -> dict:
        summary = parse_summary(state['response_text'], state['passages'])
        cited = {citation for group in summary.values() for item in group for citation in item['citations']}
        return {'result': {
            'workflow': 'summary', 'outcome': 'answer', 'account_id': state['account_id'],
            'document_id': state['document_id'], 'reference_date': state['reference_date'],
            'summary': summary, 'sources': [item for item in state['passages'] if item['citation_id'] in cited],
        }}
    
    # build the state graph writing to a shared SummaryState
    graph = StateGraph(SummaryState)
    
    # add the load, generate, and validate nodes to the graph
    graph.add_node('load_document', load)
    graph.add_node('generate_summary', generate)
    graph.add_node('validate_summary', validate)
    
    # start at the load_document node
    graph.add_edge(START, 'load_document')
    
    # if load_document returns a result, go to END; otherwise, go to generate_summary
    graph.add_conditional_edges('load_document', lambda state: 'end' if 'result' in state else 'generate',
                                {'end': END, 'generate': 'generate_summary'})
    
    # link generate_summary to validate_summary, and validate_summary to END
    graph.add_edge('generate_summary', 'validate_summary')
    graph.add_edge('validate_summary', END)
    
    # compile the graph into a callable function
    return graph.compile(name='summary')


def create_summary_model(model: ChatOllama | None = None) -> ChatOllama:
    base = model if model is not None else create_model()
    return base.model_copy(update={'num_predict': 768, 'format': Summary.model_json_schema()})


def run_summary(
    question: str,
    document_id: str | None,
    *,
    account_id: str | None = None,
    reference_date: str = REFERENCE_DATE.isoformat(),
    model: ChatOllama | None = None,
) -> dict:
    prepared = create_summary_model(model)
    record = RunRecord('summary')
    request_id = record.data['request_id']
    failure = None
    result = _terminal_result('rejected', 'invalid_input')['result']
    try:
        try:
            if not isinstance(question, str) or not question.strip() or len(question) > 2000:
                raise ValueError('A bounded nonblank question is required.')
            if any(value is not None and (not isinstance(value, str) or len(value) > 64)
                   for value in (document_id, account_id)):
                raise ValueError('Selection IDs must be bounded strings or null.')
            if not isinstance(reference_date, str) or date.fromisoformat(reference_date).isoformat() != reference_date:
                raise ValueError('Reference date must use YYYY-MM-DD.')
        except ValueError:
            pass
        else:
            # prepare the state for the summary workflow and record the input
            state = dict(
                question=question,
                document_id=document_id,
                account_id=account_id,
                reference_date=reference_date,
            )
            record.data['input'] = state.copy()
            requested = os.environ.get('LANGSMITH_TRACING', '').strip().lower() == 'true'
            enabled = requested and bool(os.environ.get('LANGSMITH_API_KEY', '').strip())
            record.data['tracing'] = ('requested' if enabled else 'missing_key') if requested else 'disabled'
            
            # run the summary workflow with or without tracing context
            with tracing_context(enabled=enabled):
                config = {'run_id': UUID(request_id), 'metadata': {'request_id': request_id}}
                result = build_summary_graph(prepared, record).invoke(state, config=config)['result']
    except (InvalidSummary, ValidationError, json.JSONDecodeError, InvalidModelResponse) as error:
        failure = error
        result = _terminal_result('failure', 'invalid_summary')['result']
    except (HTTPError, ConnectionError, ResponseError, psycopg.Error, _DocumentConnectionError) as error:
        failure = error.__cause__ if isinstance(error, _DocumentConnectionError) else error
        result = _terminal_result('failure', type(failure).__name__)['result']
    except BaseException as error:
        failure = error
        result = _terminal_result('failure', 'unexpected_error')['result']
        raise
    finally:
        # finish the run record with the outcome and store the result
        record.finish(failure)
        record.data['result'] = result.copy()
        path, record_error = None, None
        try:
            path = str(record.save(RUN_DIRECTORY))
        except OSError:
            record_error = 'save_failed'
    return dict(result, request_id=request_id, run_record_path=path, record_error=record_error)


def main() -> int:
    parser = argparse.ArgumentParser(description='Summarize one selected synthetic document.')
    parser.add_argument('--document-id')
    parser.add_argument('--account-id')
    parser.add_argument('--reference-date', default=REFERENCE_DATE.isoformat())
    parser.add_argument('--question', default='Summarize this document.')
    result = run_summary(**vars(parser.parse_args()))
    print(json.dumps(result, ensure_ascii=False))
    if result['record_error']:
        print('Local run record could not be saved. Check the output directory.', file=sys.stderr)
    else:
        print(f"Local run record: {result['run_record_path']}", file=sys.stderr)
    if (
        os.environ.get('LANGSMITH_TRACING', '').strip().lower() == 'true'
        and os.environ.get('LANGSMITH_API_KEY', '').strip()
    ):
        try:
            get_client().flush(timeout=3)
        except LangSmithError:
            warnings.warn('LangSmith trace delivery failed. Local inference was not repeated.', stacklevel=2)
    return int(result['outcome'] in ('failure', 'rejected') or result['record_error'] is not None)


if __name__ == '__main__':
    sys.exit(main())
