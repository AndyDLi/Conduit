"""Resolve one account and rank its eligible original passages with pgvector."""

from datetime import date
import psycopg
from psycopg.rows import dict_row

from .corpus.generate import VERSIONS
from .db.connection import connect
from .embeddings import INPUT_FORMAT, MODEL_TAG, IndexingError, create_embeddings, embed_text, embedding_metrics
from .model import ProviderFailure
from .seed.generate import REFERENCE_DATE


# baseline filter for eligible passages belonging to a specific account_id, document_id (optional), and source_date
_SCOPED_PASSAGES = """
    SELECT d.account_id, d.document_id, d.title, d.source_date, p.passage_number, p.text
    FROM public.documents AS d
    JOIN public.document_passages AS p ON p.document_id = d.document_id
    WHERE d.account_id = %(account_id)s
      AND (%(document_id)s::text IS NULL OR d.document_id = %(document_id)s)
      AND d.source_date <= %(reference_date)s
"""


def _stop(outcome: str, reason: str) -> dict:
    return dict(outcome=outcome, reason=reason, passages=[])


def _valid_text(value: object, max_length: int) -> bool:
    if not isinstance(value, str) or len(value) > max_length or '\x00' in value or not value.strip():
        return False
    try:
        value.encode('utf-8')
    except UnicodeEncodeError:
        return False
    return True


def _bound_read(connection: psycopg.Connection) -> None:
    connection.execute('SET TRANSACTION READ ONLY')
    connection.execute("SET LOCAL statement_timeout = '2s'")
    connection.execute("SET LOCAL lock_timeout = '2s'")


def _resolve_scope(connection: psycopg.Connection, scope: dict) -> dict | None:
    # if account_id is provided, it exists in the database
    account_id, document_id = scope['account_id'], scope['document_id']
    if account_id is not None and connection.execute(
        'SELECT 1 FROM public.accounts WHERE account_id = %s', (account_id,),
    ).fetchone() is None:
        return _stop('clarification', 'account_not_found')
    
    # if document_id is provided...
    if document_id is not None:
        header = connection.execute(
            'SELECT account_id, source_date FROM public.documents WHERE document_id = %s', (document_id,),
        ).fetchone()
        if header is None: # exists in the database
            return _stop('insufficient_evidence', 'document_not_available')
        owner, source_date = header
        if account_id not in (None, owner): # belongs to the account_id
            return _stop('clarification', 'account_document_conflict')
        if source_date > scope['reference_date']: # adheres to the reference_date
            return _stop('insufficient_evidence', 'document_not_available')
        scope['account_id'] = owner

    if not connection.execute(f'SELECT EXISTS ({_SCOPED_PASSAGES})', scope).fetchone()[0]:
        return _stop('insufficient_evidence', 'no_eligible_passages')
    return None


def _embed_question(question: str, metrics: dict) -> str:
    # generate one query vector using the serving index's embedding model and input format
    with create_embeddings() as client:
        return embed_text(client, f'task: question answering | query: {question}', metrics)


def _rank_passages(connection: psycopg.Connection, scope: dict, vector: str) -> list[dict]:
    parameters = dict(scope, vector=vector, model_tag=MODEL_TAG, input_format=INPUT_FORMAT,
                      corpus=VERSIONS['corpus_version'])
    
    # retrieve the top 12 passages ranked by cosine similarity to the question embedding
    with connection.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(f"""
            WITH scoped AS ({_SCOPED_PASSAGES})
            SELECT s.*, e.embedding OPERATOR(public.<=>) %(vector)s::public.vector AS distance
            FROM scoped AS s
            LEFT JOIN public.passage_embeddings AS e
              ON e.document_id = s.document_id AND e.passage_number = s.passage_number
             AND e.model_tag = %(model_tag)s AND e.input_format = %(input_format)s AND e.corpus_version = %(corpus)s
             AND e.source_snapshot = (
                 SELECT min(source_snapshot) FROM public.passage_embeddings
                 HAVING min(source_snapshot) = max(source_snapshot)
             )
            ORDER BY distance NULLS FIRST, s.document_id, s.passage_number
            LIMIT 12
        """, parameters).fetchall()


def validate_retrieval_input(
    question: str,
    *,
    account_id: str | None,
    document_id: str | None,
    reference_date: str,
) -> date | None:
    # validate the question, account_id, document_id, and reference_date inputs
    if not _valid_text(question, 2000) or any(
        value is not None and not _valid_text(value, 64) for value in (account_id, document_id)
    ):
        return None
    try:
        as_of = date.fromisoformat(reference_date)
    except (TypeError, ValueError):
        return None
    return as_of if as_of.isoformat() == reference_date else None


def retrieve_evidence(
    question: str,
    *,
    account_id: str | None = None,
    document_id: str | None = None,
    reference_date: str = REFERENCE_DATE.isoformat(),
    metrics: dict | None = None,
) -> dict:
    # validate the inputs and return a failure state if any are invalid
    as_of = validate_retrieval_input(
        question, account_id=account_id, document_id=document_id, reference_date=reference_date,
    )
    if as_of is None:
        return _stop('rejected', 'invalid_input')
    if account_id is None and document_id is None:
        return _stop('clarification', 'select_account')
    
    # opens a read-only database connection and resolves the scope of the request
    scope = dict(account_id=account_id, document_id=document_id, reference_date=as_of)
    try:
        connection = connect()
    except RuntimeError:
        return _stop('failure', 'database_failed')
    try:
        with connection:
            with connection.transaction():
                _bound_read(connection)
                terminal = _resolve_scope(connection, scope)
            if terminal is not None:
                return terminal
            
            # generate the embedding vector for the question and rank the eligible passages by similarity
            try:
                vector = _embed_question(question, metrics if metrics is not None else embedding_metrics())
            except ProviderFailure as error:
                return dict(error.result('rag'), passages=[])
            except IndexingError:
                return _stop('failure', 'invalid_query_embedding')
            with connection.transaction():
                _bound_read(connection)
                passages = _rank_passages(connection, scope, vector)
    except psycopg.Error:
        return _stop('failure', 'database_failed')

    if not passages:
        return _stop('insufficient_evidence', 'no_eligible_passages')
    
    # distances of None returns a failure state
    if passages[0]['distance'] is None:
        return _stop('failure', 'index_incomplete_or_incompatible')
    
    # format the passages for output, including a citation and date
    for passage in passages:
        passage['citation_id'] = f"{passage['document_id']}:p{passage['passage_number']}"
        passage['source_date'] = passage['source_date'].isoformat()
    return dict(scope, reference_date=reference_date, outcome='retrieved', passages=passages)
