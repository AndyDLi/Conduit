"""Build and publish the fixed synthetic corpus's Gemini embeddings."""

import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import sys
from time import perf_counter, sleep

from google import genai
from google.genai.errors import APIError
from google.genai.types import EmbedContentConfig, HttpOptions, HttpRetryOptions
from httpx import HTTPError
import psycopg
from psycopg.pq import TransactionStatus

from .corpus.generate import COLUMNS, VERSIONS
from .db.bootstrap import create_embedding_table
from .db.connection import connect
from .model import RUN_DIRECTORY, ProviderFailure, provider_failure
from .run_record import RunRecord
from .seed.artifacts import read_dataset
from .seed.load import table_rows

MODEL_TAG = 'gemini-embedding-2'
DIMENSIONS = 1536
INPUT_FORMAT = 'qa-v1'
MAX_PASSAGE_BYTES = 258
MAX_BUILD_ATTEMPTS = 900
CORPUS_DIRECTORY = RUN_DIRECTORY.parent / 'seeded' / 'documents'


class IndexingError(RuntimeError):
    """An indexing failure whose message is safe to show to the operator."""


def create_embeddings() -> genai.Client:
    # configure the Gemini Developer API client for single-attempt embedding requests
    key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not key or key.startswith('replace_with_'):
        raise ProviderFailure('embedding_authentication_failed')
    return genai.Client(
        api_key=key, vertexai=False,
        http_options=HttpOptions(timeout=60_000, retry_options=HttpRetryOptions(attempts=1)),
    )


def embed_text(client: genai.Client, text: str, metrics: dict) -> str:
    metrics['attempts'] += 1
    started = perf_counter()
    try:
        # request the embedding vector for the passage text from the Gemini Developer API
        response = client.models.embed_content(
            model=MODEL_TAG, contents=text, config=EmbedContentConfig(output_dimensionality=DIMENSIONS),
        )
    except (APIError, HTTPError, ConnectionError) as error:
        raise provider_failure(error, 'embedding') from None
    finally:
        metrics['seconds'] += perf_counter() - started
    
    # validate and extract the embedding vector
    embeddings = response.embeddings or []
    vector = embeddings[0].values if len(embeddings) == 1 else None
    if not vector or len(vector) != DIMENSIONS or not all(map(isfinite, vector)) or not any(vector):
        raise IndexingError('Invalid embedding vector.')
    return json.dumps(vector, allow_nan=False)


def embedding_metrics() -> dict:
    # the Gemini Developer API embedding response does not report token usage
    return dict(model=MODEL_TAG, dimensions=DIMENSIONS, attempts=0, seconds=0.0, input_tokens=None)


def _check_sources(connection, expected: dict) -> None:
    # verify the database tables contain the expected source rows
    for table, columns in COLUMNS.items():
        if sorted(table_rows(connection, table, columns)) != expected[table]:
            raise IndexingError('Database source rows differ from the versioned corpus artifacts.')


def _staged_keys(connection, identity: tuple, expected_keys: set) -> set:
    # verify the number of vector embeddings match the exact configuration requested by the pipeline
    rows = connection.execute("""
        SELECT document_id, passage_number, model_tag, input_format, corpus_version,
               source_snapshot, public.vector_dims(embedding)
        FROM conduit_embedding_work.passage_embeddings_staged
    """).fetchall()
    keys = {row[:2] for row in rows}
    if len(keys) != len(rows) or not keys <= expected_keys or any(row[2:] != (*identity, DIMENSIONS) for row in rows):
        raise IndexingError('Staged vectors use incompatible keys, model, input format, corpus, or dimensions.')
    return keys


def _embed_passages(connection, pending: list[tuple], identity: tuple, result: dict, limit: int) -> None:
    if not pending or not limit:
        return

    # process a batch of up to 'limit' passages, immediately committing each embedded vector to the staging table
    with create_embeddings() as client:
        for document, number, text in pending[:limit]:
            started = perf_counter()
            vector = embed_text(client, text, result['embedding'])
            # insert the passage embedding with its source and configuration identity
            with connection.transaction():
                connection.execute("""
                    INSERT INTO conduit_embedding_work.passage_embeddings_staged
                        (document_id, passage_number, embedding, model_tag, input_format, corpus_version, source_snapshot)
                    VALUES (%s, %s, %s::public.vector, %s, %s, %s, %s)
                """, (document, number, vector, *identity))
            result['committed_vectors'] += 1
            sleep(max(0, 1 - (perf_counter() - started)))


def _publish(connection, expected: dict, identity: tuple, keys: set) -> None:
    with connection.transaction():
        connection.execute("SET LOCAL lock_timeout = '5s'")
        connection.execute("SET LOCAL statement_timeout = '30s'")
        connection.execute("""
            LOCK TABLE public.documents, public.document_passages, public.passage_embeddings,
                       conduit_embedding_work.passage_embeddings_staged IN SHARE ROW EXCLUSIVE MODE
        """)
        
        # verify the source tables and staged vectors match the expected configuration and are complete
        _check_sources(connection, expected)
        if _staged_keys(connection, identity, keys) != keys:
            raise IndexingError('Staged index is incomplete. Resume the build before publication.')
        
        dimensions, = connection.execute("""
            SELECT atttypmod FROM pg_attribute
            WHERE attrelid = 'public.passage_embeddings'::regclass AND attname = 'embedding'
        """).fetchone()
        
        # validate the legacy index is complete and compatible with rollback
        if dimensions == 384:
            old = connection.execute("""
                SELECT document_id, passage_number, model_tag, model_digest, corpus_version
                FROM public.passage_embeddings
            """).fetchall()
            digests = {row[3] for row in old}
            if (len(old) != len(keys) or {row[:2] for row in old} != keys
                    or len(digests) != 1 or not next(iter(digests), '')
                    or any(row[2] != 'all-minilm:l6-v2' or row[4] != identity[2] for row in old)):
                raise IndexingError('The legacy index is incomplete or incompatible with rollback.')
        elif (
            dimensions != DIMENSIONS or connection.execute(
                'SELECT EXISTS (SELECT 1 FROM public.passage_embeddings)'
            ).fetchone()[0]
        ):
            raise IndexingError('Serving embedding table has an unexpected schema or index.')
        
        # checks if passage_embeddings table exists in conduit_embedding_work, indicating an existing backup
        if connection.execute("SELECT to_regclass('conduit_embedding_work.passage_embeddings')").fetchone()[0]:
            raise IndexingError('An embedding backup already exists. Check which index is serving.')
        
        # relocates the current serving index out of public and promotes the staged index to public
        connection.execute('ALTER TABLE public.passage_embeddings SET SCHEMA conduit_embedding_work')
        connection.execute('ALTER TABLE conduit_embedding_work.passage_embeddings_staged SET SCHEMA public')
        connection.execute('ALTER TABLE public.passage_embeddings_staged RENAME TO passage_embeddings')


def index_passages(
    connection: psycopg.Connection, directory: Path, result: dict, *,
    limit: int = MAX_BUILD_ATTEMPTS, publish: bool = False, expected_count: int | None = None,
) -> None:
    # initialize the telemetry/result dictionary with the baseline metadata
    result.update(stage='source', embedding=embedding_metrics(), committed_vectors=0)
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise IndexingError('Indexing requires an idle database connection.')
    if not 1 <= limit <= MAX_BUILD_ATTEMPTS:
        raise IndexingError('The attempt limit must be between 1 and 900.')
    
    # load data records and manifest metadata from the versioned corpus artifacts, formatting each passage
    records, manifest = read_dataset(directory, columns=COLUMNS, versions=VERSIONS)
    expected = {table: sorted(tuple(row[key] for key in columns) for row in records[table])
                for table, columns in COLUMNS.items()}
    titles = {row['document_id']: row['title'] for row in records['documents']}
    passages = [
        (doc, number, f'title: {titles[doc]} | text: {text}')
        for doc, number, text in expected['document_passages']
    ]
    if not passages or any(len(text.encode('utf-8')) > MAX_PASSAGE_BYTES for _, _, text in passages):
        raise IndexingError('The formatted corpus is empty or exceeds the embedding pacing bound.')

    # identify the source snapshot and embedding configuration recorded with each staged vector
    snapshot = sha256(json.dumps(expected, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    identity = (MODEL_TAG, INPUT_FORMAT, manifest['corpus_version'], snapshot)
    keys = {(doc, number) for doc, number, _ in passages}
    if len(keys) != len(passages) or (expected_count is not None and len(keys) != expected_count):
        raise IndexingError('The versioned corpus has duplicate passage keys or an unexpected count.')
    result.update(corpus_version=manifest['corpus_version'], source_snapshot=snapshot, passage_count=len(keys))

    # keep the session lock while committing each stage row independently
    with connection.transaction():
        acquired, = connection.execute("SELECT pg_try_advisory_lock(hashtext('conduit-embedding-build'))").fetchone()
    if not acquired:
        raise IndexingError('An embedding build or publication is already running.')
    try:
        with connection.transaction():
            _check_sources(connection, expected)
            if connection.execute("SELECT to_regclass('conduit_embedding_work.passage_embeddings')").fetchone()[0]:
                raise IndexingError('A backup already exists. Check which embedding index is serving.')
            connection.execute('CREATE SCHEMA IF NOT EXISTS conduit_embedding_work')
            connection.execute('REVOKE ALL ON SCHEMA conduit_embedding_work FROM PUBLIC')
            if not connection.execute(
                "SELECT to_regclass('conduit_embedding_work.passage_embeddings_staged')"
            ).fetchone()[0]:
                if publish:
                    raise IndexingError('Build the staged index before publication.')
                # creates the staging table for the new embedding index
                create_embedding_table(connection, 'conduit_embedding_work', 'passage_embeddings_staged')
            staged = _staged_keys(connection, identity, keys)
        result['existing_vectors'] = len(staged)
        
        # promote the staged index to public if requested
        if publish:
            result['stage'] = 'publish'
            _publish(connection, expected, identity, keys)
            result.update(status='indexed', stage='complete')
            return
        
        # embed any remaining passages not already staged, committing each vector to the staging table
        result['stage'] = 'embedding'
        _embed_passages(connection, [row for row in passages if row[:2] not in staged], identity, result, limit)
        result['status'] = 'ready' if len(staged) + result['committed_vectors'] == len(keys) else 'staged'
    finally:
        if not connection.closed:
            with connection.transaction():
                # release the advisory lock to prevent deadlocks
                connection.execute("SELECT pg_advisory_unlock(hashtext('conduit-embedding-build'))")


def main() -> int:
    parser = argparse.ArgumentParser(description='Build or publish the staged Gemini passage embeddings.')
    parser.add_argument('--limit', type=int, default=MAX_BUILD_ATTEMPTS)
    parser.add_argument('--publish', action='store_true')
    arguments = parser.parse_args()
    record = RunRecord('passage-index')
    result = {'stage': 'connect', 'committed_vectors': 0}
    try:
        with connect() as connection:
            # run the indexing process
            index_passages(
                connection, CORPUS_DIRECTORY, result,
                limit=arguments.limit, publish=arguments.publish, expected_count=2400,
            )
    except (RuntimeError, ValueError, TypeError, KeyError, OSError, HTTPError,
            psycopg.Error, KeyboardInterrupt) as error:
        record.finish(error)
        result.update(status='failed', error=type(error).__name__)
        if isinstance(error, (IndexingError, ProviderFailure)):
            result['reason'] = str(error)
        elif isinstance(error, psycopg.Error) and error.sqlstate:
            result['sqlstate'] = error.sqlstate
        if result['stage'] == 'publish' and isinstance(error, (psycopg.OperationalError, KeyboardInterrupt)):
            result['reason'] = 'Check active and backup table identities before retrying publication.'
    else:
        record.finish()
        
    saved = record.save_result(RUN_DIRECTORY, result)
    failed = result['status'] == 'failed' or saved['record_error'] is not None
    print(json.dumps(saved, sort_keys=True), file=sys.stderr if failed else sys.stdout)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
