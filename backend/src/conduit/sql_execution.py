"""Safely execute a single, pre-validated SQl query against a read-only least-privileged PostgreSQL connection."""

from time import monotonic

import psycopg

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


def execute_sql(sql: str) -> dict:
    validation = validate_sql(sql)
    if validation != 'valid':
        return {'outcome': 'rejected', 'reason': validation}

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
    except psycopg.Error as error:
        reason = {'57014': 'query_cancelled', '55P03': 'lock_unavailable'}.get(error.sqlstate, 'database_error')
        result = {'outcome': 'failure', 'reason': reason, 'sqlstate': error.sqlstate}
    return dict(result, execution_seconds=monotonic() - started)
