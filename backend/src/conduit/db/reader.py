"""Provision and open the restricted login for generated SQL."""

import os
import sys

import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus

from .connection import connect

READER_ROLE = 'conduit_reader'
READ_TABLES = ('accounts', 'contracts', 'support_tickets')


def _reader_password() -> str:
    password = os.environ.get('CONDUIT_SQL_PASSWORD')
    if not password:
        raise RuntimeError('Set CONDUIT_SQL_PASSWORD to the private reader password.')
    return password


def connect_reader() -> psycopg.Connection:
    return psycopg.connect(
        user=READER_ROLE,
        password=_reader_password(),
        require_auth='scram-sha-256',
        connect_timeout=5,
        application_name='conduit_sql',
    )


def _check_reader_privileges(connection: psycopg.Connection) -> None:
    unexpected = connection.execute("""
        SELECT has_database_privilege(%(role)s, current_database(), 'TEMP, CREATE')
            OR EXISTS (SELECT FROM pg_namespace WHERE has_schema_privilege(%(role)s, oid, 'CREATE'))
            OR EXISTS (
                SELECT FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname !~ '^pg_' AND n.nspname <> 'information_schema'
                  AND c.relkind IN ('r', 'p', 'v', 'm', 'f')
                  AND has_schema_privilege(%(role)s, n.oid, 'USAGE')
                  AND (
                      has_any_column_privilege(%(role)s, c.oid, 'INSERT, UPDATE')
                      OR has_table_privilege(%(role)s, c.oid, 'DELETE, TRUNCATE, TRIGGER')
                      OR ((n.nspname <> 'public' OR c.relname <> ALL(%(tables)s))
                          AND has_any_column_privilege(%(role)s, c.oid, 'SELECT'))
                  )
            )
    """, {'role': READER_ROLE, 'tables': list(READ_TABLES)}).fetchone()[0]
    if unexpected:
        raise RuntimeError('The reader has unexpected effective privileges. Review existing grants.')


def provision_reader(connection: psycopg.Connection, password: str) -> None:
    if not password:
        raise RuntimeError('Set CONDUIT_SQL_PASSWORD to the private reader password.')
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise RuntimeError('Reader setup requires an idle database connection.')

    role = sql.Identifier(READER_ROLE)
    database = sql.Identifier(connection.info.dbname)
    tables = sql.SQL(', ').join(sql.Identifier('public', name) for name in READ_TABLES)

    with connection.transaction():
        connection.execute('SET LOCAL search_path = pg_catalog, pg_temp')
        connection.execute("SET LOCAL lock_timeout = '5s'")
        connection.execute("SET LOCAL statement_timeout = '15s'")
        plain_tables = connection.execute("""
            SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public' AND c.relname = ANY(%s) AND c.relkind = 'r'
              AND NOT EXISTS (SELECT FROM pg_inherits WHERE c.oid IN (inhparent, inhrelid))
        """, (list(READ_TABLES),)).fetchall()
        if {row[0] for row in plain_tables} != set(READ_TABLES):
            raise RuntimeError('Reader setup requires the three approved plain tables without inheritance.')

        verifier = connection.pgconn.encrypt_password(password.encode(), READER_ROLE.encode(), b'scram-sha-256')
        try:
            connection.execute(sql.SQL(
                'CREATE ROLE {} LOGIN NOSUPERUSER NOINHERIT NOCREATEDB NOCREATEROLE '
                'NOREPLICATION NOBYPASSRLS PASSWORD {}'
            ).format(role, sql.Literal(verifier.decode('ascii'))))
        except psycopg.errors.DuplicateObject:
            raise RuntimeError('The reader role already exists. Review it before provisioning again.') from None

        connection.execute(sql.SQL('GRANT CONNECT ON DATABASE {} TO {}').format(database, role))
        connection.execute(sql.SQL('GRANT USAGE ON SCHEMA public TO {}').format(role))
        connection.execute(sql.SQL('GRANT SELECT ON TABLE {} TO {}').format(tables, role))
        connection.execute(sql.SQL('REVOKE TEMPORARY ON DATABASE {} FROM PUBLIC').format(database))
        _check_reader_privileges(connection)


def main() -> int:
    try:
        password = _reader_password()
        with connect() as connection:
            provision_reader(connection, password)
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 1
    except psycopg.Error as error:
        print(f'Reader setup failed (SQLSTATE {error.sqlstate or "unavailable"}).', file=sys.stderr)
        return 1

    print(f'Provisioned {READER_ROLE}.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
