"""Initialize the database and add embedding storage to an existing base schema."""

import json
from pathlib import Path
import sys

import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus

from .connection import connect

SCHEMA_FILE = Path(__file__).resolve().parents[3] / 'sql' / 'schema.sql'
EMBEDDINGS_FILE = SCHEMA_FILE.with_name('passage_embeddings.sql')
TABLES = {'accounts', 'contracts', 'support_tickets', 'documents', 'document_passages'}


def create_embedding_table(connection, schema: str, table: str) -> None:
    definition = sql.SQL(EMBEDDINGS_FILE.read_text(encoding='utf-8'))
    connection.execute(definition.format(table=sql.Identifier(schema, table)), prepare=False)


def bootstrap(connection):
    # ensure the connection is not actively in a transaction
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise RuntimeError('Setup requires an idle database connection.')
    
    with connection.transaction():
        # set timeouts to avoid indefinite blocking in case of locks or long-running statements
        connection.execute("SET LOCAL lock_timeout = '5s'")
        connection.execute("SET LOCAL statement_timeout = '15s'")
        connection.execute("SELECT pg_advisory_xact_lock(hashtext('conduit-bootstrap'))")
        
        # inspect the database's public schema for existing relations
        relations = connection.execute("""
            SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p', 'v', 'm', 'f', 'S')
              AND NOT EXISTS (
                  SELECT FROM pg_depend d WHERE d.classid = 'pg_class'::regclass
                  AND d.objid = c.oid AND d.deptype = 'e'
              )
        """).fetchall()
        
        # apply the schema if no tables exist, or verify that the existing tables match the expected set
        existing = {row[0] for row in relations}
        if not existing:
            connection.execute(SCHEMA_FILE.read_text(encoding='utf-8'), prepare=False)
        elif existing not in (TABLES, TABLES | {'passage_embeddings'}):
            raise RuntimeError('Refusing partial or unrelated existing schema objects.')
        
        # check for the pgvector extension and create the passage_embeddings table if needed
        vector = connection.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
        if vector is None:
            raise RuntimeError('The project database requires the vector extension.')
        if 'passage_embeddings' not in existing:
            create_embedding_table(connection, 'public', 'passage_embeddings')
        server = connection.info.parameter_status('server_version')
    return {'postgresql': server, 'pgvector': vector[0]}


def main():
    try:
        with connect() as connection:
            print(json.dumps(bootstrap(connection)))
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 1
    except (psycopg.Error, OSError) as error:
        state = getattr(error, 'sqlstate', None) or 'unavailable'
        print(f'Database setup failed (SQLSTATE {state}). Check service logs and setup files.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
