"""Read selector metadata and original evidence from PostgreSQL."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date

from psycopg import Cursor
from psycopg.rows import dict_row

from .db.connection import configure_source_read, connect


@contextmanager
def _read() -> Iterator[Cursor[dict]]:
    with connect() as connection:
        configure_source_read(connection)
        
        # yield a cursor that returns rows as dictionaries
        with connection.cursor(row_factory=dict_row) as cursor:
            yield cursor


def _page(rows: list[dict], limit: int, offset: int) -> dict:
    return {'items': rows[:limit], 'next_offset': offset + limit if len(rows) > limit else None}


def list_accounts(q: str, limit: int, offset: int) -> dict:
    with _read() as cursor:
        # search for accounts where the name contains the query string or the account matches the query string
        rows = cursor.execute("""
            SELECT account_id, name
            FROM public.accounts
            WHERE strpos(lower(name), lower(%s)) > 0 OR account_id = %s
            ORDER BY account_id
            LIMIT %s OFFSET %s
        """, (q, q, limit + 1, offset)).fetchall()
    return _page(rows, limit, offset)


def list_documents(account_id: str, reference_date: date, limit: int, offset: int) -> dict | None:
    with _read() as cursor:
        if cursor.execute('SELECT 1 FROM public.accounts WHERE account_id = %s', (account_id,)).fetchone() is None:
            return None
        
        # search for documents for the account that adheres to the reference date
        rows = cursor.execute("""
            SELECT document_id, title, document_type, source_date
            FROM public.documents
            WHERE account_id = %s AND source_date <= %s
            ORDER BY document_id
            LIMIT %s OFFSET %s
        """, (account_id, reference_date, limit + 1, offset)).fetchall()
    return _page(rows, limit, offset)


def get_passage(account_id: str, document_id: str, passage_number: int, reference_date: date) -> dict | None:
    with _read() as cursor:
        # search for the passage in the document for the account that adheres to the reference date
        passage = cursor.execute("""
            SELECT d.account_id, d.document_id, d.title, d.source_date, p.passage_number, p.text
            FROM public.documents AS d
            JOIN public.document_passages AS p ON p.document_id = d.document_id
            WHERE d.account_id = %s AND d.document_id = %s AND p.passage_number = %s AND d.source_date <= %s
        """, (account_id, document_id, passage_number, reference_date)).fetchone()
    if passage is not None:
        passage['citation_id'] = f'{document_id}:p{passage_number}'
    return passage


def document_header(document_id: str) -> tuple[str, date] | None:
    with _read() as cursor:
        row = cursor.execute(
            'SELECT account_id, source_date FROM public.documents WHERE document_id = %s', (document_id,),
        ).fetchone()
    return (row['account_id'], row['source_date']) if row else None
