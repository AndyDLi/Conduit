"""Load verified artifacts in one transaction without replacing existing rows."""

from datetime import date
from decimal import Decimal
import hashlib

from psycopg import sql
from psycopg.pq import TransactionStatus

from .artifacts import COLUMNS, encode, read_dataset


def table_rows(connection, name, columns):
    query = sql.SQL('SELECT {} FROM public.{} ORDER BY {}').format(
        sql.SQL(', ').join(map(sql.Identifier, columns)),
        sql.Identifier(name),
        sql.SQL(', ').join(map(sql.Identifier, columns)),
    )
    return [tuple(str(value) if isinstance(value, (date, Decimal)) else value for value in row)
            for row in connection.execute(query).fetchall()]


def load_dataset(connection, directory):
    records, manifest = read_dataset(directory)
    return load_records(connection, records, manifest)


def load_records(connection, records, manifest, *, columns=COLUMNS, parents=None):
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise RuntimeError('Loading requires an idle database connection.')
    expected = {name: sorted(tuple(row[field] for field in fields) for row in records[name])
                for name, fields in columns.items()}
    dataset_id = hashlib.sha256(encode(manifest)).hexdigest()

    with connection.transaction():
        # Hold the tables stable while checking and loading the dataset.
        connection.execute("SET LOCAL lock_timeout = '5s'")
        connection.execute("SET LOCAL statement_timeout = '30s'")
        tables = list(dict.fromkeys([*(COLUMNS if parents is not None else {}), *columns]))
        connection.execute(sql.SQL('LOCK TABLE {} IN SHARE ROW EXCLUSIVE MODE').format(
            sql.SQL(', ').join(sql.Identifier('public', name) for name in tables),
        ))
        if parents is not None:
            for name, fields in COLUMNS.items():
                parent_rows = sorted(tuple(row[field] for field in fields) for row in parents[name])
                if table_rows(connection, name, fields) != parent_rows:
                    raise RuntimeError(
                        'Database relational rows differ from the source artifacts. Nothing was loaded.'
                    )
        existing = {name: table_rows(connection, name, fields) for name, fields in columns.items()}
        if any(existing.values()):
            if existing != expected:
                kind = 'corpus' if parents is not None else 'relational'
                raise RuntimeError(f'Existing {kind} data differs from this dataset. Nothing was replaced.')
            status = 'unchanged'
        else:
            # Load parents first and let database constraints reject invalid children.
            for name, fields in columns.items():
                command = sql.SQL('COPY public.{} ({}) FROM STDIN').format(
                    sql.Identifier(name),
                    sql.SQL(', ').join(map(sql.Identifier, fields)),
                )
                with connection.cursor().copy(command) as copy:
                    for row in expected[name]:
                        copy.write_row(row)
            actual = {name: table_rows(connection, name, fields) for name, fields in columns.items()}
            if actual != expected:
                raise ValueError('Loaded values differ from the artifacts. The load was rolled back.')
            status = 'loaded'
    return {
        'status': status,
        'counts': manifest['counts'],
        'dataset_version': manifest['dataset_version'],
        'dataset_id': dataset_id,
    }
