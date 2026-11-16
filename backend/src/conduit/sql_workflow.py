"""Orchestrate SQL generation, execution, and self-repair using LangGraph and LangChain."""

from typing import TypedDict
from uuid import UUID

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from .model import MAX_GENERATION_ATTEMPTS, RUN_DIRECTORY, ChatModel, ProviderFailure, get_tracing_mode
from .run_record import RunRecord
from .seed.generate import REFERENCE_DATE
from .sql_candidate import (
    INVALID_SQL_MODEL_RESPONSE,
    SqlCandidate,
    SqlClarification,
    SqlPromptTooLong,
    build_sql_prompt,
    generate_sql_candidate,
)
from .sql_execution import execute_sql

REPAIR_HINTS = {
    '42703': 'PostgreSQL could not resolve a column. Check column names and aliases.',
    '42803': 'PostgreSQL rejected the grouping. Check which columns need grouping or aggregation.',
}


class SqlState(TypedDict, total=False):
    question: str
    account_id: str | None
    reference_date: str
    prompt: str
    candidate: SqlCandidate
    result: dict | None
    model_error: str
    context: dict | None


def _can_repair(result: dict) -> bool:
    return (
        result['outcome'] == 'failure'
        and result.get('reason') == 'database_error'
        and result.get('sqlstate') in REPAIR_HINTS
    )


def build_sql_graph(model: ChatModel | None, record: RunRecord):
    def model_failure(reason: str, error: Exception) -> dict:
        error_type = type(error).__name__
        attempts = record.data['attempts']
        if attempts:
            attempts[-1]['error'] = error_type
        return {'result': dict(workflow='sql', outcome='failure', reason=reason), 'model_error': error_type}

    def generate(prompt: str) -> dict:
        try:
            # prompts the LLM to generate a SQL candidate
            response = generate_sql_candidate(prompt, model, record)
        except INVALID_SQL_MODEL_RESPONSE as error:
            return model_failure('invalid_model_response', error)
        except ProviderFailure as error:
            return {'result': error.result('sql'), 'model_error': error.reason}
        
        # return either a clarification request or the generated SQL candidate
        if isinstance(response, SqlClarification):
            return {'result': dict(workflow='sql', outcome='clarification', clarification=response.clarification)}
        return {'candidate': response, 'result': None}

    def execute(state: SqlState, *, repaired: bool = False) -> dict:
        # runs the generated SQL against the database and records the outcome
        candidate = state['candidate']
        context = state.get('context')
        account = state['account_id'] if context is not None else None
        result = execute_sql(candidate.sql, account_id=account, result_scope=(context or {}).get('result_scope'))
        record.data['attempts'][-1]['sql_execution'] = {
            key: result[key] for key in ('outcome', 'reason', 'sqlstate', 'execution_seconds') if key in result
        }
        
        if result['outcome'] == 'success':
            result.update(
                outcome='answer',
                sql=result.get('sql', candidate.sql),
                row_meaning=candidate.row_meaning,
                account_id=state['account_id'],
                reference_date=state['reference_date'],
            )
        elif repaired and _can_repair(result):
            result['reason'] = 'repair_exhausted'
        elif _can_repair(result) and len(record.data['attempts']) >= MAX_GENERATION_ATTEMPTS:
            result['reason'] = 'repair_budget_exhausted'
        return {'result': dict(result, workflow='sql')}

    def repair(state: SqlState) -> dict:
        # re-prompts the LLM to generate a repaired SQl candidate based on the failed SQL and a repair hint
        first = state['result']
        try:
            prompt = build_sql_prompt(
                state['question'],
                state['account_id'],
                state['reference_date'],
                repair={'failed_sql': state['candidate'].sql, 'hint': REPAIR_HINTS[first['sqlstate']]},
                context=state.get('context'),
            )
        except SqlPromptTooLong:
            return {'result': dict(first, reason='repair_prompt_too_long')}
        return generate(prompt)

    def after_generation(state: SqlState) -> str:
        return 'execute' if state['result'] is None else 'end'
    
    # build the state graph for the SQL workflow
    graph = StateGraph(SqlState)
    
    # add nodes for generating SQL, executing it, repairing it, and executing the repaired SQL
    graph.add_node('generate_sql', lambda state: generate(state['prompt']))
    graph.add_node('execute_sql', execute)
    graph.add_node('repair_sql', repair)
    graph.add_node('execute_repaired_sql', lambda state: execute(state, repaired=True))
    
    # start at the generate_sql node
    graph.add_edge(START, 'generate_sql')
    
    # add conditional edges based on the state after generating SQL, executing it, and repairing it
    graph.add_conditional_edges('generate_sql', after_generation, {'end': END, 'execute': 'execute_sql'})
    graph.add_conditional_edges(
        'execute_sql',
        lambda state: 'repair' if _can_repair(state['result']) else 'end',
        {'end': END, 'repair': 'repair_sql'},
    )
    graph.add_conditional_edges('repair_sql', after_generation, {'end': END, 'execute': 'execute_repaired_sql'})
    
    # link the execute_repaired_sql node to the end of the graph
    graph.add_edge('execute_repaired_sql', END)
    
    # compile the graph into an executable workflow
    return graph.compile(name='sql')


def run_sql(
    question: str,
    *,
    account_id: str | None = None,
    reference_date: str = REFERENCE_DATE.isoformat(),
    model: ChatModel | None = None,
    context: dict | None = None,
    include_execution: bool = False,
) -> dict:
    record = RunRecord('sql')
    request_id = record.data['request_id']
    result = dict(workflow='sql', outcome='rejected', reason='invalid_input')
    failure, model_error = None, None

    try:
        try:
            prompt = build_sql_prompt(question, account_id, reference_date, context=context)
        except SqlPromptTooLong:
            result['reason'] = 'prompt_too_long'
        except ValueError:
            pass
        else:
            # create the initial SQL state and record the prompt and tracing mode
            state = SqlState(question=question, account_id=account_id, reference_date=reference_date)
            record.data['input'] = dict(state, context=context) if context is not None else state.copy()
            state.update(prompt=prompt, context=context)
            record.data['tracing'] = get_tracing_mode()
            
            # invoke the SQL workflow graph with tracing enabled if requested
            with tracing_context(enabled=record.data['tracing'] == 'requested'):
                config = {'run_id': UUID(request_id), 'metadata': {'request_id': request_id}}
                final_state = build_sql_graph(model, record).invoke(state, config=config)
            result = final_state['result']
            model_error = final_state.get('model_error')
    except BaseException as error:
        failure = error
        result = dict(workflow='sql', outcome='failure', reason='unexpected_error')
        raise
    finally:
        # record the final result and any failure information
        record.finish(failure, error_type=model_error or (
            result.get('reason') if result['outcome'] == 'failure' else None
        ))
        saved_result = record.save_result(RUN_DIRECTORY, result, include_execution=include_execution)

    return saved_result
