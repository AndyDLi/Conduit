"""Run a standalone SQL request through LangGraph."""

from json import JSONDecodeError
from typing import TypedDict

from httpx import HTTPError
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from ollama import ResponseError
from pydantic import ValidationError

from .model import InvalidModelResponse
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


class SqlState(TypedDict, total=False):
    question: str
    account_id: str | None
    reference_date: str
    prompt: str
    candidate: SqlCandidate
    result: dict


def build_sql_graph(model: ChatOllama, record: RunRecord):
    def generate(state: SqlState) -> dict:
        try:
            response = generate_sql_candidate(state['prompt'], model, record)
        except (InvalidModelResponse, ValidationError, JSONDecodeError, UnicodeDecodeError, TypeError):
            return {'result': dict(workflow='sql', outcome='failure', reason='invalid_model_response')}
        except (HTTPError, ConnectionError, ResponseError) as error:
            return {'result': dict(workflow='sql', outcome='failure', reason=type(error).__name__)}

        if isinstance(response, SqlClarification):
            return {'result': dict(workflow='sql', outcome='clarification', clarification=response.clarification)}
        return {'candidate': response}

    def execute(state: SqlState) -> dict:
        candidate = state['candidate']
        result = execute_sql(candidate.sql)
        if result['outcome'] == 'success':
            result.update(
                outcome='answer',
                sql=candidate.sql,
                row_meaning=candidate.row_meaning,
                account_id=state['account_id'],
                reference_date=state['reference_date'],
            )
        return {'result': dict(result, workflow='sql')}

    graph = StateGraph(SqlState)
    graph.add_node('generate_sql', generate)
    graph.add_node('execute_sql', execute)
    graph.add_edge(START, 'generate_sql')
    graph.add_conditional_edges(
        'generate_sql',
        lambda state: 'end' if 'result' in state else 'execute',
        {'end': END, 'execute': 'execute_sql'},
    )
    graph.add_edge('execute_sql', END)
    return graph.compile(name='sql')


def run_sql(
    question: str,
    *,
    account_id: str | None = None,
    reference_date: str = REFERENCE_DATE.isoformat(),
    model: ChatOllama | None = None,
) -> dict:
    try:
        prompt = build_sql_prompt(question, account_id, reference_date)
    except SqlPromptTooLong:
        return dict(workflow='sql', outcome='rejected', reason='prompt_too_long')
    except ValueError:
        return dict(workflow='sql', outcome='rejected', reason='invalid_input')

    state = SqlState(question=question, account_id=account_id, reference_date=reference_date, prompt=prompt)
    return build_sql_graph(create_sql_model(model), RunRecord('sql')).invoke(state)['result']
