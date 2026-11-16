"""Serve Conduit's workflows over a local HTTP serve via FastAPI."""

from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError
from contextlib import closing
from datetime import date
import json
import logging
import os
from threading import Lock
from typing import Annotated

from anyio import BrokenResourceError, ClosedResourceError, create_memory_object_stream, create_task_group
from anyio import from_thread, to_thread
from anyio.streams.memory import MemoryObjectSendStream
from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.runtime import RunControl
from pglast import ast, parse_sql
from pglast.parser import ParseError
from pglast.stream import RawStream
from pglast.visitors import Visitor
import psycopg
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator
from starlette.types import Receive, Scope, Send

from . import source_lookup
from .chat_workflow import ChatRequest, stream_chat
from .rag_workflow import run_rag
from .run_record import RESULT_JSON
from .seed.generate import REFERENCE_DATE
from .sql_workflow import run_sql
from .workflow import run_summary

def _configure_frontend_cors(application: FastAPI) -> None:
    origin = os.environ.get('CONDUIT_FRONTEND_ORIGIN')
    if origin == '*':
        raise ValueError('CONDUIT_FRONTEND_ORIGIN must be an exact origin.')
    if origin:
        application.add_middleware(CORSMiddleware, allow_origins=[origin], allow_methods=['GET', 'POST'])


app = FastAPI(title='Conduit') # initialize the FastAPI app
_configure_frontend_cors(app) # configure CORS for the frontend origin specified in the environment variable
logger = logging.getLogger('uvicorn.error') # initialize the logger for uvicorn error messages
workflow_lock = Lock() # create a Thread lock to ensure only one inference request is processed at a time

SelectionId = Annotated[str, Field(max_length=64, pattern=r'^[^\x00]*$')]
LookupId = Annotated[str, Path(max_length=64, pattern=r'^[^\x00]*[^\s\x00][^\x00]*$')]
CitationId = Annotated[str, Path(max_length=76, pattern=r'^[^\x00]{1,64}:p[1-9][0-9]{0,9}$')]
LookupLimit = Annotated[int, Query(ge=1, le=100)]
LookupOffset = Annotated[int, Query(ge=0, le=10_000)]
DEFAULT_REFERENCE_DATE = REFERENCE_DATE.isoformat()
MAX_JS_SAFE_INTEGER = (1 << 53) - 1
COMMON_FIELDS = ('workflow', 'outcome', 'reason', 'clarification', 'request_id', 'record_error')
ANSWER_FIELDS = {
    'sql': ('sql', 'row_meaning', 'account_id', 'reference_date', 'columns', 'rows', 'truncated'),
    'summary': ('summary', 'sources', 'account_id', 'document_id', 'reference_date'),
    'rag': ('answer', 'sources', 'account_id', 'document_id', 'reference_date'),
}
OUTCOME_STATUS = {'rejected': 422, 'failure': 500}
QUOTA_MESSAGES = {
    'generation_rate_limited': 'Generation is temporarily rate limited.',
    'generation_daily_quota_exhausted': 'The daily generation quota is exhausted.',
    'embedding_rate_limited': 'Retrieval is temporarily rate limited.',
    'embedding_daily_quota_exhausted': 'The daily embedding quota is exhausted.',
}


def _validate_reference_date(value: str) -> str:
    if date.fromisoformat(value).isoformat() != value:
        raise ValueError('Reference date must use YYYY-MM-DD.')
    return value


ReferenceDate = Annotated[str, AfterValidator(_validate_reference_date)]
LookupDate = Annotated[ReferenceDate, Query(min_length=10, max_length=10)]


class SqlRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')

    question: str = Field(min_length=1, max_length=2000)
    account_id: SelectionId | None = None
    reference_date: ReferenceDate = Field(default=DEFAULT_REFERENCE_DATE, min_length=10, max_length=10)

    @field_validator('question')
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('Question must contain nonblank text.')
        return value


class SummaryRequest(SqlRequest):
    document_id: SelectionId | None = None


class _FilterExcerpts(Visitor):
    """Target WHERE, HAVING, JOIN ON, and FILTER clauses and stores a
    filters list of dicts with the clause and its rendered expression."""
    
    def __init__(self):
        self.filters: list[dict[str, str | None]] = []

    def _add(self, clause: str, expression: ast.Node | None) -> None:
        if expression is None:
            return
        try:
            rendered = RawStream()(expression)
            if parse_sql(f'SELECT 1 WHERE {rendered}')[0].stmt.whereClause != expression:
                raise ValueError('The rendered expression differs from the executed query.')
        except (ParseError, RecursionError, TypeError, ValueError) as error:
            logger.warning('Could not render SQL %s expression (%s).', clause, type(error).__name__)
            rendered = None
        self.filters.append({'clause': clause, 'expression': rendered})

    def visit_SelectStmt(self, _, node: ast.SelectStmt) -> None:
        self._add('WHERE', node.whereClause)
        self._add('HAVING', node.havingClause)

    def visit_JoinExpr(self, _, node: ast.JoinExpr) -> None:
        self._add('JOIN ON', node.quals)

    def visit_FuncCall(self, _, node: ast.FuncCall) -> None:
        self._add('FILTER', node.agg_filter)


def _sql_explanation(result: dict) -> str:
    # return a human-readable explanation of the SQL query result, including row count and meaning
    count = len(result['rows'])
    if result['truncated']:
        description = f'Showing the first {count} rows. The query returned more.'
    elif count == 0:
        description = 'The query returned no rows.'
    else:
        unit = 'row' if count == 1 else 'rows'
        description = f'Returned {count} {unit}.'
    meaning = result['row_meaning']
    separator = ' ' if meaning.endswith(('.', '!', '?')) else '. '
    return meaning + separator + description


def _serve(workflow: str, run: Callable[..., dict], body: SqlRequest) -> JSONResponse:
    # acquire the workflow lock to ensure that only one inference request is processed at a time
    if not workflow_lock.acquire(blocking=False):
        return JSONResponse(dict(workflow=workflow, outcome='failure', reason='inference_busy'), status_code=503)
    
    try:
        try:
            # run the specified workflow with the provided request body and return the result
            result = run(**body.model_dump())
        finally:
            # release the workflow lock to allow other inference requests to be processed
            workflow_lock.release()
        
        # build the baseline telemetry payload
        payload = {field: result[field] for field in COMMON_FIELDS if field in result}
        if result['outcome'] == 'answer':
            # add workflow-specific fields to the payload if the workflow produced an answer
            payload.update({field: result[field] for field in ANSWER_FIELDS[workflow]})
            
            # add additional metadata (filters and explanation) for SQl workflow results
            if workflow == 'sql':
                excerpts = _FilterExcerpts()
                excerpts(parse_sql(result['sql']))
                payload['interpreted_filters'] = excerpts.filters
                payload['explanation'] = _sql_explanation(result)
                payload = RESULT_JSON.dump_python(payload, mode='json')
        
        # handle quota-related failures with a 429 and a Retry-After header if applicable
        message = QUOTA_MESSAGES.get(result.get('reason'))
        if result['outcome'] == 'failure' and message is not None:
            delay = result.get('retry_after')
            headers = {'Retry-After': str(delay)} if type(delay) is int and delay >= 0 else None
            return JSONResponse(dict(payload, message=message), status_code=429, headers=headers)
        return JSONResponse(payload, status_code=OUTCOME_STATUS.get(result['outcome'], 200))
    except Exception as error:
        logger.error('Unexpected %s workflow error (%s).', workflow, type(error).__name__)
        return JSONResponse(dict(workflow=workflow, outcome='failure', reason='unexpected_error'), status_code=500)


def _chat_lines(body: ChatRequest, control: RunControl) -> Iterator[bytes]:
    try:
        with closing(stream_chat(body, control)) as events:
            for event in events:
                if control.drain_requested:
                    return
                if 'result' in event:
                    result = event['result']
                    fields = COMMON_FIELDS + ('context', 'execution', 'retry_after')
                    if result['outcome'] == 'answer':
                        fields += ANSWER_FIELDS[result['workflow']] + ('scope_note',)
                    payload = {key: result[key] for key in fields if key in result}
                    if result['outcome'] == 'answer' and result['workflow'] == 'sql':
                        payload['rows'] = [
                            [
                                str(cell) if type(cell) is int and abs(cell) > MAX_JS_SAFE_INTEGER else cell
                                for cell in row
                            ]
                            for row in result['rows']
                        ]
                    event['result'] = payload
                line = json.dumps(RESULT_JSON.dump_python(event, mode='json'), ensure_ascii=False, allow_nan=False)
                yield (line + '\n').encode()
    except Exception as error:
        if not control.drain_requested:
            logger.error('Unexpected chat workflow error (%s).', type(error).__name__)
            yield b'{"type":"error","result":{"outcome":"failure","reason":"unexpected_error"}}\n'


class _ChatResponse(StreamingResponse):
    def __init__(self, body: ChatRequest):
        super().__init__((), media_type='application/x-ndjson')
        self.request_body = body
        self.control = RunControl()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not workflow_lock.acquire(blocking=False):
            busy = JSONResponse(dict(workflow=None, outcome='failure', reason='inference_busy'), status_code=503)
            await busy(scope, receive, send)
            return
        try:
            await self._send_chat(receive, send)
        finally:
            workflow_lock.release()

    async def _send_chat(self, receive: Receive, send: Send) -> None:
        outbound, incoming = create_memory_object_stream[bytes](1)
        self.body_iterator = incoming

        async def produce() -> None:
            with outbound:
                await to_thread.run_sync(self._produce, outbound)

        async with create_task_group() as tasks:
            async def watch_disconnect() -> None:
                await self.listen_for_disconnect(receive)
                self.control.request_drain('client_disconnected')
                tasks.cancel_scope.cancel()

            tasks.start_soon(watch_disconnect)
            tasks.start_soon(produce)
            try:
                await super().stream_response(send)
            except OSError:
                return
            finally:
                self.control.request_drain('client_disconnected')
                incoming.close()
                tasks.cancel_scope.cancel()

    def _produce(self, outbound: MemoryObjectSendStream[bytes]) -> None:
        with closing(_chat_lines(self.request_body, self.control)) as lines:
            try:
                for line in lines:
                    from_thread.run(outbound.send, line)
            except (BrokenResourceError, ClosedResourceError, CancelledError):
                if not self.control.drain_requested:
                    raise


@app.exception_handler(RequestValidationError)
@app.exception_handler(400)
async def invalid_request(_: Request, __: Exception) -> JSONResponse:
    return JSONResponse(dict(outcome='rejected', reason='invalid_request'), status_code=422)


def _serve_lookup(
    read: Callable[..., dict | None], *, missing_reason: str = 'not_found', **parameters,
) -> JSONResponse:
    try:
        # read the data from the source lookup function with the provided parameters
        result = read(**parameters)
    except (psycopg.Error, RuntimeError) as error:
        logger.error('Source lookup database error (%s).', type(error).__name__)
        return JSONResponse(dict(outcome='failure', reason='database_failed'), status_code=500)
    
    if result is None:
        return JSONResponse(dict(outcome='failure', reason=missing_reason), status_code=404)
    return JSONResponse(jsonable_encoder(result))


@app.get('/health')
async def health() -> dict[str, str]:
    return {'status': 'ok'}


@app.post('/sql')
def sql(body: SqlRequest) -> JSONResponse:
    return _serve('sql', run_sql, body)


@app.post('/summary')
def summary(body: SummaryRequest) -> JSONResponse:
    return _serve('summary', run_summary, body)


@app.post('/rag')
def rag(body: SummaryRequest) -> JSONResponse:
    return _serve('rag', run_rag, body)


@app.post('/chat')
async def chat(body: ChatRequest) -> StreamingResponse:
    return _ChatResponse(body)


@app.get('/accounts')
def accounts(
    q: Annotated[str, Query(max_length=64, pattern=r'^[^\x00]*$')] = '',
    limit: LookupLimit = 50,
    offset: LookupOffset = 0,
) -> JSONResponse:
    # serve the list of accounts matching the query string
    return _serve_lookup(source_lookup.list_accounts, q=q, limit=limit, offset=offset)


@app.get('/accounts/{account_id}/documents')
def documents(
    account_id: LookupId,
    reference_date: LookupDate = DEFAULT_REFERENCE_DATE,
    limit: LookupLimit = 50,
    offset: LookupOffset = 0,
) -> JSONResponse:
    # serve the list of documents for the specified account id and reference date
    return _serve_lookup(
        source_lookup.list_documents,
        missing_reason='account_not_found',
        account_id=account_id,
        reference_date=date.fromisoformat(reference_date),
        limit=limit,
        offset=offset,
    )


@app.get('/accounts/{account_id}/sources/{citation_id}')
def source(
    account_id: LookupId,
    citation_id: CitationId,
    reference_date: LookupDate = DEFAULT_REFERENCE_DATE,
) -> JSONResponse:
    # serve the passage for the specified account id, document id, passage number, and reference date
    document_id, _, number = citation_id.rpartition(':p')
    passage_number = int(number)
    if not document_id.strip() or passage_number > 2_147_483_647:
        raise HTTPException(status_code=400)
    return _serve_lookup(
        source_lookup.get_passage,
        missing_reason='passage_not_found',
        account_id=account_id,
        document_id=document_id,
        passage_number=passage_number,
        reference_date=date.fromisoformat(reference_date),
    )
