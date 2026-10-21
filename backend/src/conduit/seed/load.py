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
        sql.Identifier(columns[0]),
    )
    return [tuple(str(value) if isinstance(value, (date, Decimal)) else value for value in row)
            for row in connection.execute(query).fetchall()]


def load_dataset(connection, directory):
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise RuntimeError('Loading requires an idle database connection.')
    records, manifest = read_dataset(directory)
    expected = {name: sorted(tuple(row[column] for column in columns) for row in records[name])
                for name, columns in COLUMNS.items()}
    dataset_id = hashlib.sha256(encode(manifest)).hexdigest()

    with connection.transaction():
        # Hold the tables stable while checking and loading the dataset.
        connection.execute("SET LOCAL lock_timeout = '5s'")
        connection.execute("SET LOCAL statement_timeout = '30s'")
        connection.execute('LOCK TABLE public.accounts, public.contracts, public.support_tickets '
                           'IN SHARE ROW EXCLUSIVE MODE')
        existing = {name: table_rows(connection, name, columns) for name, columns in COLUMNS.items()}
        if any(existing.values()):
            if existing != expected:
                raise RuntimeError('Existing relational data differs from this dataset. Nothing was replaced.')
            status = 'unchanged'
        else:
            # Load parents first and let database constraints reject invalid children.
            for name, columns in COLUMNS.items():
                command = sql.SQL('COPY public.{} ({}) FROM STDIN').format(
                    sql.Identifier(name),
                    sql.SQL(', ').join(map(sql.Identifier, columns)),
                )
                with connection.cursor().copy(command) as copy:
                    for row in expected[name]:
                        copy.write_row(row)
            actual = {name: table_rows(connection, name, columns) for name, columns in COLUMNS.items()}
            if actual != expected:
                raise ValueError('Loaded values differ from the artifacts. The load was rolled back.')
            status = 'loaded'
    return {
        'status': status,
        'counts': manifest['counts'],
        'dataset_version': manifest['dataset_version'],
        'dataset_id': dataset_id,
    }
