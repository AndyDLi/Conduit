"""Create the approved schema once and reject incompatible existing definitions."""

import hashlib
import json
from pathlib import Path
import sys

import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus

from .connection import connect

SQL_DIR = Path(__file__).resolve().parents[3] / 'sql'
SCHEMA_FILE = SQL_DIR / 'schema.sql'
VERSION = 'schema-v1'


def signature(connection):
    rows = connection.execute((SQL_DIR / 'schema_signature.sql').read_text()).fetchall()
    digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    return rows, digest


def bootstrap(connection):
    """Apply setup atomically using an idle connection and roll back if it fails."""
    
    # Protect any work already owned by the caller.
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise RuntimeError('Setup requires an idle database connection.')

    source = SCHEMA_FILE.read_bytes()
    source_hash = hashlib.sha256(source).hexdigest()

    with connection.transaction():
        # Bound execution and prevent competing setup runs.
        connection.execute("SET LOCAL lock_timeout = '5s'")
        connection.execute("SET LOCAL statement_timeout = '15s'")
        connection.execute("SELECT pg_advisory_xact_lock(hashtext('conduit-bootstrap'))")

        server = connection.info.parameter_status('server_version')
        if connection.info.server_version // 10000 != 16:
            raise RuntimeError('Setup requires PostgreSQL major version 16.')

        # Read the saved schema marker.
        comment = connection.execute("SELECT obj_description('public'::regnamespace, 'pg_namespace')").fetchone()[0]
        rows, current = signature(connection)

        if comment in (None, 'standard public schema'):
            if rows:
                raise RuntimeError('Refusing existing objects in an unrecognized schema.')

            # Create the schema and record its verified structure.
            connection.execute(source.decode('utf-8'), prepare=False)
            _, current = signature(connection)
            stamp = {'version': VERSION, 'source': source_hash, 'signature': current}
            connection.execute(sql.SQL('COMMENT ON SCHEMA public IS {}').format(sql.Literal(json.dumps(stamp))))
        else:
            try:
                stamp = json.loads(comment)
            except ValueError:
                raise RuntimeError('Unrecognized schema version marker.') from None

            expected = {'version': VERSION, 'source': source_hash, 'signature': current}
            if stamp != expected:
                raise RuntimeError('The schema or setup file has changed. An explicit migration is required.')

        vector = connection.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
        if vector != ('0.8.7',):
            raise RuntimeError('Setup requires pgvector version 0.8.7.')

    return {'schema': VERSION, 'postgresql': server, 'pgvector': vector[0]}


def main():
    try:
        with connect() as connection:
            print(json.dumps(bootstrap(connection)))
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 1
    except (psycopg.Error, OSError) as error:
        # Report failures without exposing connection details.
        state = getattr(error, 'sqlstate', None) or 'unavailable'
        print(f'Database setup failed (SQLSTATE {state}). Check service logs and setup files.', file=sys.stderr)
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
