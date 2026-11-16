"""Safely execute a single, pre-validated SQl query against a read-only least-privileged PostgreSQL connection."""

from time import monotonic

import psycopg
from psycopg import sql as pg_sql
from pglast import ast, parse_sql
from pglast.stream import RawStream
from pglast.visitors import Visitor

from .db.reader import connect_reader
from .sql_validation import validate_sql

MAX_RESULT_ROWS = 100


def _read_query(connection: psycopg.Connection, sql: str) -> dict:
    with connection.transaction():
        connection.execute('SET TRANSACTION READ ONLY')
        connection.execute('SET LOCAL search_path = pg_catalog, pg_temp')
        connection.execute('SET LOCAL standard_conforming_strings = on')
        connection.execute("SET LOCAL statement_timeout = '2s'")
        connection.execute("SET LOCAL lock_timeout = '1s'")
        
        # fetch the query results with a scrollable cursor to avoid loading all rows into memory at once
        with connection.cursor('conduit_result', scrollable=False) as cursor:
            cursor.execute(sql)
            rows = cursor.fetchmany(MAX_RESULT_ROWS + 1)
            columns = [{'name': column.name, 'type_oid': column.type_code} for column in cursor.description]

    return {
        'outcome': 'success',
        'columns': columns,
        'rows': rows[:MAX_RESULT_ROWS],
        'truncated': len(rows) > MAX_RESULT_ROWS,
    }


def _scoped_sql(query: str, account_id: str | None, scope: dict | None) -> str | None:
    table, key = {
        'accounts': ('accounts', 'account_id'), 'contracts': ('contracts', 'contract_id'),
        'tickets': ('support_tickets', 'ticket_id'),
    }[scope['kind'] if scope else 'accounts']
    ids = pg_sql.Literal(scope['ids']).as_string() if scope else None
    account_filter = 'account_id = ' + pg_sql.Literal(account_id).as_string() if account_id is not None else None

    class RestrictScans(Visitor):
        scanned = False
        unsupported = False

        def visit_ColumnRef(self, _, node):
            if len(node.fields) > 2:
                self.unsupported = True

        def visit_RangeVar(self, _, node):
            if node.schemaname != 'public':
                return
            self.scanned = True
            filters = [account_filter] if account_filter else []
            if ids is not None:
                if node.relname == table or table == 'accounts':
                    filters.append(f'{key} = ANY ({ids})')
                else:
                    self.unsupported = True
                    return
            scan = parse_sql(f"SELECT * FROM ONLY public.{node.relname} WHERE {' AND '.join(filters)}")[0].stmt
            return ast.RangeSubselect(subquery=scan, alias=node.alias or ast.Alias(aliasname=node.relname))

    statement = parse_sql(query)[0].stmt
    visitor = RestrictScans()
    scoped = visitor(statement)
    return RawStream()(scoped) if visitor.scanned and not visitor.unsupported else None


def execute_sql(sql: str, *, account_id: str | None = None, result_scope: dict | None = None) -> dict:
    validation = validate_sql(sql)
    if validation != 'valid':
        return {'outcome': 'rejected', 'reason': validation}
    
    # rewrite the SQL query to restrict access based on account_id or result_scope if provided
    rewritten = account_id is not None or result_scope is not None
    if rewritten:
        sql = _scoped_sql(sql, account_id, result_scope)
        if sql is None:
            return {'outcome': 'rejected', 'reason': 'unsupported_scope'}

    started = monotonic()
    try:
        connection = connect_reader()
    except (RuntimeError, psycopg.Error) as error:
        return {
            'outcome': 'failure',
            'reason': 'connection_failed',
            'sqlstate': getattr(error, 'sqlstate', None),
            'execution_seconds': monotonic() - started,
        }

    try:
        with connection as reader:
            result = _read_query(reader, sql)
            if rewritten:
                result['sql'] = sql
    except psycopg.Error as error:
        reason = {'57014': 'query_cancelled', '55P03': 'lock_unavailable'}.get(error.sqlstate, 'database_error')
        result = {'outcome': 'failure', 'reason': reason, 'sqlstate': error.sqlstate}
    return dict(result, execution_seconds=monotonic() - started)
