"""Resolve a bounded turn and dispatch to one existing workflow."""

from collections.abc import Iterator
from contextlib import closing
from datetime import date
import os
import re
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessageChunk
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import RunControl, Runtime
from langsmith import tracing_context
import psycopg
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator

from .model import chat_model_streaming, get_tracing_mode
from .rag_workflow import run_rag
from .response_cache import run_with_cache
from .seed.generate import REFERENCE_DATE
from .source_lookup import document_header
from .sql_workflow import run_sql
from .workflow import run_summary

PROGRESS_NODES = {
    'resolve_context', 'load_document', 'retrieve_passages', 'generate_sql', 'execute_sql',
    'repair_sql', 'execute_repaired_sql',
}
PREVIEW_NODES = {'generate_summary', 'generate_answer'}

ID_COLUMNS = {'accounts': 'account_id', 'contracts': 'contract_id', 'tickets': 'ticket_id'}
SelectionId = Annotated[str, StringConstraints(max_length=64, pattern=r'^[^\x00]*[^\s\x00][^\x00]*$')]
Question = Annotated[str, StringConstraints(max_length=2000, pattern=r'^[^\x00]*[^\s\x00][^\x00]*$')]


def _canonical_date(value: str) -> str:
    if date.fromisoformat(value).isoformat() != value:
        raise ValueError('Reference date must use YYYY-MM-DD.')
    return value


ReferenceDate = Annotated[str, AfterValidator(_canonical_date)]


class Selection(BaseModel):
    """Track the active session state, including account, document, and reference date."""
    model_config = ConfigDict(strict=True, extra='forbid')

    account_id: SelectionId | None = None
    document_id: SelectionId | None = None
    reference_date: ReferenceDate | None = None


class ResultScope(BaseModel):
    """Restricts follow-up context to a subset of up to 20 distinct record IDs."""
    model_config = Selection.model_config

    kind: Literal['accounts', 'contracts', 'tickets']
    ids: Annotated[list[SelectionId], Field(max_length=20)]
    complete: bool

    @field_validator('ids')
    @classmethod
    def distinct_ids(cls, ids: list[str]) -> list[str]:
        if len(set(ids)) != len(ids):
            raise ValueError('Result scope IDs must be distinct.')
        return ids


class Context(Selection):
    """Track the active session state, including previous question and result scope."""
    previous_question: Question | None = None
    result_scope: ResultScope | None = None


class ChatRequest(Selection):
    question: Question
    context: Context | None = None
    reset: bool = False


class ChatState(TypedDict, total=False):
    request: ChatRequest
    context: Context
    route: str
    row_scope: ResultScope | None
    background: str | None
    include_execution: bool
    bypass_cache: bool
    result: dict


def _stop(context: Context, reason: str, message: str | None = None, *, outcome: str = 'clarification') -> ChatState:
    return dict(context=context, result=dict(workflow=None, outcome=outcome, reason=reason, clarification=message))


def _intent(question: str) -> str | None:
    """Uses regex patterns to route questions to summary, rag, sql, or flags mixed intentions for clarification."""
    summary = re.search(r'\b(?:summari[sz]e|summary)\b', question)
    narrative = re.search(
        r'\b(?:concerns?|evidence|documented|documents? say|prefer|preparation|reporting)\b', question,
    )
    exact = re.search(
        r'\b(?:accounts|account id|count|how many|tickets?|contracts?|renew\w*|acv|industry)\b', question,
    )
    if (summary or narrative) and re.search(
        r'\b(?:count|how many|acv|contract values?|renewal dates?|(?:list|show) (?:open )?tickets)\b', question,
    ):
        return 'mixed'
    return 'summary' if summary else 'rag' if narrative else 'sql' if exact else None


def _resolve(state: ChatState) -> ChatState:
    # initialize or inherit session context
    request = state['request']
    prior = Context() if request.reset else request.context or Context()
    previous_date = prior.reference_date or REFERENCE_DATE.isoformat()
    cutoff = request.reference_date or previous_date
    context = prior.model_copy(update={'reference_date': cutoff})
    if cutoff != previous_date:
        context.result_scope = context.previous_question = None
    question = request.question.lower().strip()
    
    # block any questions that attempt prohibited SQL operations
    if re.match(r'(?:(?:please|can you|could you|would you)\s+)*(?:delete|drop|truncate|insert|update|alter|remove)\b',
                question):
        return _stop(context, 'prohibited', outcome='rejected')
    
    # retrieve the document header
    account = request.account_id or prior.account_id
    document = request.document_id or (prior.document_id if account == prior.account_id else None)
    if account != prior.account_id:
        context.account_id = account
        context.document_id = context.result_scope = context.previous_question = None
    if document:
        try:
            header = document_header(document)
        except (psycopg.Error, RuntimeError):
            return _stop(context, 'database_failed', outcome='failure')
        if header is None or header[1].isoformat() > cutoff:
            context.document_id = None
            return _stop(context, 'document_not_available', outcome='insufficient_evidence')
        expected_account = request.account_id if request.document_id else account
        if expected_account and expected_account != header[0]:
            return _stop(context, 'account_document_conflict', 'Which account or document should I use?')
        account = header[0]    
    if account != context.account_id:
        context.result_scope = context.previous_question = None
    context.account_id, context.document_id = account, document
    if account and set(re.findall(r'\ba\d{6}\b', question)) - {account.lower()}:
        return _stop(context, 'account_conflict', 'Which account selection should I use?')
    
    # determine the workflow route
    route = _intent(question)
    if route == 'mixed':
        return _stop(context, 'narrow_request', 'Should I query the records or answer using the documents?')
    
    # determine whether the question refers to previously shown rows or results
    target = re.search(r'\b(these|those|shown|displayed) (rows|results|accounts|contracts|tickets)\b', question)
    refers_to_rows = target or (
        route in (None, 'sql') and re.search(r'\b(those|these|which ones|of them)\b', question)
    )
    scope = context.result_scope if refers_to_rows else None
    if refers_to_rows:
        if not scope or not scope.ids:
            return _stop(context, 'select_result_scope', 'Which rows do you mean? You can restate the full query.')
        shown = target and target[1] in ('shown', 'displayed')
        if not scope.complete and (not shown or re.search(r'\ball (?:of )?(?:those|these)\b', question)):
            return _stop(context, 'incomplete_result_scope',
                         'Should I use the shown rows or run a newly specified full query?')
        if (target and target[2] in ID_COLUMNS and target[2] != scope.kind) or route in ('summary', 'rag'):
            return _stop(context, 'narrow_request', 'Which entity should I use for the follow-up?')
    
    # determine the route, and if the question is a follow-up and in the same scope as the prior question
    follow_up = refers_to_rows or re.match(r'^(?:and\b|what about\b|how about\b)', question)
    same_scope = (account, document, cutoff) == (prior.account_id, prior.document_id, previous_date)
    background = prior.previous_question if follow_up and same_scope else None
    route = route or ('sql' if scope else _intent(background.lower()) if background else None)
    named_subject = re.search(r'\b(?:has|did|for|from)\s+[A-Z][\w.&-]*', request.question)
    account_reference = re.search(r"\b(?:its|their|they|them|this account|that account)\b", question)
    if (not account and (route == 'rag' or (account_reference and not scope))) or (
        route == 'rag' and named_subject and not request.account_id
    ):
        return _stop(context, 'select_account', 'Which account should I use?')
    if route == 'summary' and not document:
        return _stop(context, 'select_document', 'Which document should I summarize?')

    if route not in ('sql', 'summary', 'rag'):
        return _stop(context, 'select_workflow', 'Do you want exact records, a document summary, or cited evidence?')
    return dict(context=context, route=route, row_scope=scope, background=background)


def _result_scope(result: dict) -> ResultScope | None:
    columns = [column['name'] for column in result.get('columns', [])]
    children = [kind for kind in ('contracts', 'tickets') if ID_COLUMNS[kind] in columns]
    kind = children[0] if children else 'accounts'
    column = ID_COLUMNS[kind]
    if len(children) > 1 or columns.count(column) != 1:
        return None
    ids = [row[columns.index(column)] for row in result.get('rows', [])]
    pattern = r'A\d{6}' if kind == 'accounts' else rf'{column[0].upper()}\d{{6}}-[1-9]\d{{0,2}}'
    if not ids or any(not isinstance(value, str) or not re.fullmatch(pattern, value) for value in ids):
        return None
    distinct = list(dict.fromkeys(ids))
    return ResultScope(kind=kind, ids=distinct[:20], complete=not result['truncated'] and len(distinct) <= 20)


def _dispatch(state: ChatState, runtime: Runtime) -> ChatState:
    # map the resolved route to the corresponding workflow runner
    route, context, scope = state['route'], state['context'], state.get('row_scope')
    runner = {'sql': run_sql, 'summary': run_summary, 'rag': run_rag}[route]
    inputs = dict(account_id=context.account_id, reference_date=context.reference_date)
    if route != 'sql':
        inputs.update(document_id=context.document_id, previous_question=state['background'])
    else:
        inputs['context'] = {'result_scope': scope.model_dump()} if scope else {}
        if state['background']:
            inputs['context']['previous_question'] = state['background']
    question = state['request'].question
    if state.get('include_execution'):
        resolved = context.model_dump(include={'account_id', 'document_id', 'reference_date'})
        result = run_with_cache(
            route, question, resolved, inputs, lambda: runner(question, include_execution=True, **inputs),
            bypass=state.get('bypass_cache', False), control=runtime.control,
        )
    else:
        result = runner(question, **inputs)
    context = context.model_copy(update={'previous_question': question})
    if route == 'sql' and result['outcome'] == 'answer':
        context.result_scope = _result_scope(result)
        if scope:
            result = dict(result, scope_note=f'Limited to {len(scope.ids)} retained IDs from the shown rows.')
    return dict(context=context, result=result)


def build_chat_graph():
    # construct a state graph for the chat workflow
    graph = StateGraph(ChatState)
    
    # add the resolve_context node and set it to START
    graph.add_node('resolve_context', _resolve)
    graph.add_edge(START, 'resolve_context')
    
    # add the dispatch nodes for each workflow and connect them to END
    for name in ('sql', 'summary', 'rag'):
        graph.add_node(name, _dispatch)
        graph.add_edge(name, END)
        
    # add conditional edges from resolve_context to the workflow nodes based on the route
    graph.add_conditional_edges(
        'resolve_context', lambda state: state.get('route', END), ['sql', 'summary', 'rag', END],
    )
    
    return graph.compile(name='chat')


CHAT_GRAPH = build_chat_graph()


def _chat_result(state: ChatState) -> dict:
    return dict(state['result'], context=state['context'].model_dump())


def run_chat(question: str, **fields) -> dict:
    try:
        request = ChatRequest(question=question, **fields)
    except ValidationError:
        return dict(workflow=None, outcome='rejected', reason='invalid_input')
    with tracing_context(enabled=get_tracing_mode() == 'requested'):
        state = CHAT_GRAPH.invoke({'request': request})
    return _chat_result(state)


def stream_chat(request: ChatRequest, control: RunControl, *, bypass_cache: bool = False) -> Iterator[dict]:
    result = None
    with chat_model_streaming(control), tracing_context(enabled=get_tracing_mode() == 'requested'):
        parts = CHAT_GRAPH.stream(
            {'request': request, 'include_execution': True, 'bypass_cache': bypass_cache},
            version='v2', stream_mode=['updates', 'messages'], subgraphs=True, control=control,
        )
        with closing(parts):
            for part in parts:
                if part['type'] == 'messages':
                    chunk, metadata = part['data']
                    if isinstance(chunk, AIMessageChunk) and metadata.get('langgraph_node') in PREVIEW_NODES:
                        if text := chunk.text:
                            yield dict(type='delta', text=text)
                elif part['type'] == 'updates':
                    for node, update in part['data'].items():
                        if node in PROGRESS_NODES:
                            yield dict(type='progress', stage=node)
                        if not part['ns'] and isinstance(update, dict) and 'result' in update:
                            result = _chat_result(update)
    if result is None:
        raise RuntimeError('Chat graph finished without a result.')
    result.setdefault('execution', {'request_seconds': None, 'generation_attempts': []})
    if bypass_cache or os.getenv('CONDUIT_REDIS_PORT', '').strip():
        result.setdefault('cache', {'status': 'bypassed'})
    yield dict(type='error' if result['outcome'] == 'failure' else 'final', result=result)
