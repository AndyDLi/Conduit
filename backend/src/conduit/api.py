"""Serve Conduit's standalone workflows over local HTTP."""

from collections.abc import Callable
from datetime import date
import logging
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pglast import ast, parse_sql
from pglast.parser import ParseError
from pglast.stream import RawStream
from pglast.visitors import Visitor
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .run_record import RESULT_JSON
from .seed.generate import REFERENCE_DATE
from .sql_workflow import run_sql
from .workflow import run_summary

app = FastAPI(title='Conduit')
logger = logging.getLogger('uvicorn.error')
workflow_lock = Lock()

SelectionId = Annotated[str, Field(max_length=64, pattern=r'^[^\x00]*$')]
COMMON_FIELDS = ('workflow', 'outcome', 'reason', 'clarification', 'request_id', 'record_error')
ANSWER_FIELDS = {
    'sql': ('sql', 'row_meaning', 'account_id', 'reference_date', 'columns', 'rows', 'truncated'),
    'summary': ('summary', 'sources', 'account_id', 'document_id', 'reference_date'),
}
OUTCOME_STATUS = {'rejected': 422, 'failure': 500}


class SqlRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')

    question: str = Field(min_length=1, max_length=2000)
    account_id: SelectionId | None = None
    reference_date: str = Field(default=REFERENCE_DATE.isoformat(), min_length=10, max_length=10)

    @field_validator('question')
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('Question must contain nonblank text.')
        return value

    @field_validator('reference_date')
    @classmethod
    def validate_reference_date(cls, value: str) -> str:
        if date.fromisoformat(value).isoformat() != value:
            raise ValueError('Reference date must use YYYY-MM-DD.')
        return value


class SummaryRequest(SqlRequest):
    document_id: SelectionId | None = None


class _FilterExcerpts(Visitor):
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
    if not workflow_lock.acquire(blocking=False):
        return JSONResponse(dict(workflow=workflow, outcome='failure', reason='inference_busy'), status_code=503)
    try:
        try:
            result = run(**body.model_dump())
        finally:
            workflow_lock.release()

        payload = {field: result[field] for field in COMMON_FIELDS if field in result}
        if result['outcome'] == 'answer':
            payload.update({field: result[field] for field in ANSWER_FIELDS[workflow]})
            if workflow == 'sql':
                excerpts = _FilterExcerpts()
                excerpts(parse_sql(result['sql']))
                payload['interpreted_filters'] = excerpts.filters
                payload['explanation'] = _sql_explanation(result)
                payload = RESULT_JSON.dump_python(payload, mode='json')
        return JSONResponse(payload, status_code=OUTCOME_STATUS.get(result['outcome'], 200))
    except Exception as error:
        logger.error('Unexpected %s workflow error (%s).', workflow, type(error).__name__)
        return JSONResponse(dict(workflow=workflow, outcome='failure', reason='unexpected_error'), status_code=500)


@app.exception_handler(RequestValidationError)
@app.exception_handler(400)
async def invalid_request(_: Request, __: Exception) -> JSONResponse:
    return JSONResponse(dict(outcome='rejected', reason='invalid_request'), status_code=422)


@app.get('/health')
async def health() -> dict[str, str]:
    return {'status': 'ok'}


@app.post('/sql')
def sql(body: SqlRequest) -> JSONResponse:
    return _serve('sql', run_sql, body)


@app.post('/summary')
def summary(body: SummaryRequest) -> JSONResponse:
    return _serve('summary', run_summary, body)
