"""Run a standalone SQL request through LangGraph."""

from json import JSONDecodeError
from typing import TypedDict
from uuid import UUID

from httpx import HTTPError
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from ollama import ResponseError
from pydantic import TypeAdapter, ValidationError

from .model import RUN_DIRECTORY, InvalidModelResponse, get_tracing_mode
from .run_record import RunRecord
from .seed.generate import REFERENCE_DATE
from .sql_candidate import (
    SqlCandidate,
    SqlClarification,
    SqlPromptTooLong,
    build_sql_prompt,
    create_sql_model,
    generate_sql_candidate,
)
from .sql_execution import execute_sql

REPAIR_HINTS = {
    '42703': 'PostgreSQL could not resolve a column. Check column names and aliases.',
    '42803': 'PostgreSQL rejected the grouping. Check which columns need grouping or aggregation.',
}
SQL_RESULT_JSON = TypeAdapter(dict)


class SqlState(TypedDict, total=False):
    question: str
    account_id: str | None
    reference_date: str
    prompt: str
    candidate: SqlCandidate
    result: dict | None
    model_error: str


def _can_repair(result: dict) -> bool:
    return (
        result['outcome'] == 'failure'
        and result.get('reason') == 'database_error'
        and result.get('sqlstate') in REPAIR_HINTS
    )


def build_sql_graph(model: ChatOllama, record: RunRecord):
    def model_failure(reason: str, error: Exception) -> dict:
        error_type = type(error).__name__
        attempts = record.data['attempts']
        if attempts:
            attempts[-1]['error'] = error_type
        return {'result': dict(workflow='sql', outcome='failure', reason=reason), 'model_error': error_type}

    def generate(prompt: str) -> dict:
        try:
            response = generate_sql_candidate(prompt, model, record)
        except (InvalidModelResponse, ValidationError, JSONDecodeError, UnicodeDecodeError, TypeError) as error:
            return model_failure('invalid_model_response', error)
        except (HTTPError, ConnectionError, ResponseError) as error:
            return model_failure(type(error).__name__, error)

        if isinstance(response, SqlClarification):
            return {'result': dict(workflow='sql', outcome='clarification', clarification=response.clarification)}
        return {'candidate': response, 'result': None}

    def execute(state: SqlState, *, repaired: bool = False) -> dict:
        candidate = state['candidate']
        result = execute_sql(candidate.sql)
        record.data['attempts'][-1]['sql_execution'] = {
            key: result[key] for key in ('outcome', 'reason', 'sqlstate', 'execution_seconds') if key in result
        }

        if result['outcome'] == 'success':
            result.update(
                outcome='answer',
                sql=candidate.sql,
                row_meaning=candidate.row_meaning,
                account_id=state['account_id'],
                reference_date=state['reference_date'],
            )
        elif repaired and _can_repair(result):
            result['reason'] = 'repair_exhausted'
        return {'result': dict(result, workflow='sql')}

    def repair(state: SqlState) -> dict:
        first = state['result']
        try:
            prompt = build_sql_prompt(
                state['question'],
                state['account_id'],
                state['reference_date'],
                repair={'failed_sql': state['candidate'].sql, 'hint': REPAIR_HINTS[first['sqlstate']]},
            )
        except SqlPromptTooLong:
            return {'result': dict(first, reason='repair_prompt_too_long')}
        return generate(prompt)

    def after_generation(state: SqlState) -> str:
        return 'execute' if state['result'] is None else 'end'

    graph = StateGraph(SqlState)
    graph.add_node('generate_sql', lambda state: generate(state['prompt']))
    graph.add_node('execute_sql', execute)
    graph.add_node('repair_sql', repair)
    graph.add_node('execute_repaired_sql', lambda state: execute(state, repaired=True))
    graph.add_edge(START, 'generate_sql')
    graph.add_conditional_edges('generate_sql', after_generation, {'end': END, 'execute': 'execute_sql'})
    graph.add_conditional_edges(
        'execute_sql',
        lambda state: 'repair' if _can_repair(state['result']) else 'end',
        {'end': END, 'repair': 'repair_sql'},
    )
    graph.add_conditional_edges('repair_sql', after_generation, {'end': END, 'execute': 'execute_repaired_sql'})
    graph.add_edge('execute_repaired_sql', END)
    return graph.compile(name='sql')


def run_sql(
    question: str,
    *,
    account_id: str | None = None,
    reference_date: str = REFERENCE_DATE.isoformat(),
    model: ChatOllama | None = None,
) -> dict:
    record = RunRecord('sql')
    request_id = record.data['request_id']
    result = dict(workflow='sql', outcome='rejected', reason='invalid_input')
    failure, model_error = None, None

    try:
        try:
            prompt = build_sql_prompt(question, account_id, reference_date)
        except SqlPromptTooLong:
            result['reason'] = 'prompt_too_long'
        except ValueError:
            pass
        else:
            state = SqlState(question=question, account_id=account_id, reference_date=reference_date)
            record.data['input'] = state.copy()
            state['prompt'] = prompt
            record.data['tracing'] = get_tracing_mode()
            with tracing_context(enabled=record.data['tracing'] == 'requested'):
                config = {'run_id': UUID(request_id), 'metadata': {'request_id': request_id}}
                final_state = build_sql_graph(create_sql_model(model), record).invoke(state, config=config)
            result = final_state['result']
            model_error = final_state.get('model_error')
    except BaseException as error:
        failure = error
        result = dict(workflow='sql', outcome='failure', reason='unexpected_error')
        raise
    finally:
        record.finish(failure, error_type=model_error)
        record.data['result'] = SQL_RESULT_JSON.dump_python(result, mode='json')
        path, record_error = None, None
        try:
            path = str(record.save(RUN_DIRECTORY))
        except OSError:
            record_error = 'save_failed'

    return dict(result, request_id=request_id, run_record_path=path, record_error=record_error)
