"""Embed the fixed source corpus through LangChain and publish its vectors atomically."""

import json
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

from httpx import HTTPError, Timeout
from langchain_ollama import OllamaEmbeddings
from ollama import Client, ResponseError
import psycopg
from psycopg.pq import TransactionStatus

from .corpus.generate import COLUMNS, VERSIONS
from .db.connection import connect
from .model import RUN_DIRECTORY
from .run_record import RunRecord
from .seed.artifacts import read_dataset
from .seed.load import table_rows

MODEL_TAG = 'all-minilm:l6-v2'
OLLAMA_URL = 'http://127.0.0.1:11434'
DIMENSIONS = 384
CONTEXT_TOKENS = 256
MAX_PASSAGE_BYTES = 200
BATCH_SIZE = 32
CORPUS_DIRECTORY = RUN_DIRECTORY.parent / 'seeded' / 'documents'


class IndexingError(RuntimeError):
    """An indexing failure whose message is safe to show to the operator."""


def create_embeddings() -> OllamaEmbeddings:
    # configures and returns a LangChain OllamaEmbeddings instance
    return OllamaEmbeddings(
        model=MODEL_TAG,
        base_url=OLLAMA_URL,
        num_ctx=CONTEXT_TOKENS,
        keep_alive=120,
        client_kwargs={'timeout': Timeout(120, connect=3), 'trust_env': False, 'follow_redirects': False},
    )


def get_model_digest() -> str:
    client = Client(host=OLLAMA_URL, timeout=Timeout(5, connect=3), trust_env=False, follow_redirects=False)
    try:
        # guarantee that the embeddings are generated using an exact, immutable model version
        for model in client.list().models:
            if model.model == MODEL_TAG and model.digest:
                return model.digest
    finally:
        client.close()
    raise IndexingError(f'Install the approved local Ollama model {MODEL_TAG} before indexing.')


def _check_storage(connection, expected: dict, digest: str, corpus_version: str, result: dict) -> bool:
    # verify the database tables contain the expected source rows
    for table, columns in COLUMNS.items():
        if sorted(table_rows(connection, table, columns)) != expected[table]:
            raise IndexingError('Database source rows differ from the versioned corpus artifacts.')
    
    # verify the number of vector embeddings match the exact configuration requested by the pipeline
    count, matching = connection.execute('''
        SELECT count(*), count(*) FILTER (
            WHERE model_tag = %s AND model_digest = %s AND corpus_version = %s
              AND public.vector_dims(embedding) = %s
        ) FROM public.passage_embeddings
    ''', (MODEL_TAG, digest, corpus_version, DIMENSIONS)).fetchone()
    result['existing_vectors'] = count
    if count and count != matching:
        raise IndexingError('Existing vectors use incompatible model, corpus, or dimension settings.')
    if count and count != len(expected['document_passages']):
        raise IndexingError('Existing vectors form a partial index. Review storage before retrying.')
    return count > 0


def _embed_passages(passages: list[tuple], result: dict) -> list[tuple]:
    if any(not text.strip() or len(text.encode('utf-8')) > MAX_PASSAGE_BYTES for _, _, text in passages):
        raise IndexingError(f'Passages must be nonblank and at most {MAX_PASSAGE_BYTES} UTF-8 bytes.')
    
    # create the embedding model and process the passages in batches, accumulating the results
    model = create_embeddings()
    rows = []
    for start in range(0, len(passages), BATCH_SIZE):
        batch = passages[start:start + BATCH_SIZE]
        result['batch_attempts'] += 1
        started = perf_counter()
        try:
            # generate the embedding vectors for the batch of passages
            vectors = model.embed_documents([text for _, _, text in batch])
        finally:
            result['embedding_seconds'] += perf_counter() - started

        if len(vectors) != len(batch) or any(
            len(vector) != DIMENSIONS or not all(map(isfinite, vector)) or not any(vector) for vector in vectors
        ):
            raise IndexingError(f'Invalid embedding vectors in batch {result["batch_attempts"]}.')
        
        # accumulate the passage identifiers and their corresponding embedding vectors for database insertion
        rows.extend((doc, number, json.dumps(vector, allow_nan=False))
                    for (doc, number, _), vector in zip(batch, vectors, strict=True))
        result['embedded_passages'] += len(batch)
    return rows


def index_passages(connection: psycopg.Connection, directory: Path, result: dict) -> None:
    # initialize the telemetry/result dictionary with the baseline metadata
    result.update(stage='source', model_tag=MODEL_TAG, dimensions=DIMENSIONS, context_tokens=CONTEXT_TOKENS,
                  batch_size=BATCH_SIZE, batch_attempts=0, embedded_passages=0, committed_vectors=0,
                  embedding_seconds=0.0, database_seconds=0.0, embedding_tokens=None)
    
    if connection.info.transaction_status != TransactionStatus.IDLE:
        raise IndexingError('Indexing requires an idle database connection.')
    records, manifest = read_dataset(directory, columns=COLUMNS, versions=VERSIONS)
    expected = {table: sorted(tuple(row[key] for key in columns) for row in records[table])
                for table, columns in COLUMNS.items()}
    passages = expected['document_passages']
    if not passages:
        raise IndexingError('The source corpus has no passages to index.')
    
    # update the result dictionary with the corpus version, dataset version, passage count, and the model digest
    corpus_version = manifest['corpus_version']
    result.update(corpus_version=corpus_version, dataset_version=manifest['dataset_version'],
                  passage_count=len(passages), stage='model_inventory')
    digest = get_model_digest()
    result.update(model_digest=digest, stage='storage_check')
    
    # run _check_storage in a read-only transaction to verify the database state before embedding
    started = perf_counter()
    try:
        with connection.transaction():
            connection.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            connection.execute("SET LOCAL statement_timeout = '15s'")
            complete = _check_storage(connection, expected, digest, corpus_version, result)
    finally:
        result['database_seconds'] += perf_counter() - started
    if complete:
        result.update(status='unchanged', stage='complete')
        return
    
    # generate the embedding vectors for the passages via _embed_passages
    result['stage'] = 'embedding'
    rows = _embed_passages(passages, result)
    result['stage'] = 'model_inventory'
    if get_model_digest() != digest:
        raise IndexingError('The local Ollama model changed during indexing. Rerun with the intended model.')
    
    result['stage'] = 'publish'
    started = perf_counter()
    try:
        with connection.transaction():
            connection.execute("SET LOCAL lock_timeout = '5s'")
            connection.execute("SET LOCAL statement_timeout = '30s'")
            connection.execute('''
                LOCK TABLE public.documents, public.document_passages, public.passage_embeddings
                IN SHARE ROW EXCLUSIVE MODE
            ''')
            complete = _check_storage(connection, expected, digest, corpus_version, result)
            
            if not complete:
                # insert the passage embeddings into the database in a single atomic transaction
                with connection.cursor() as cursor:
                    cursor.executemany('''
                        INSERT INTO public.passage_embeddings
                            (document_id, passage_number, embedding, model_tag, model_digest, corpus_version)
                        VALUES (%s, %s, %s::public.vector, %s, %s, %s)
                    ''', ((*row, MODEL_TAG, digest, corpus_version) for row in rows))
                result['stage'] = 'commit'
    except (psycopg.Error, KeyboardInterrupt) as error:
        state = getattr(error, 'sqlstate', None)
        if result['stage'] == 'commit' and (state is None or state.startswith('08') or state == '40003'):
            result['committed_vectors'] = None
        raise
    finally:
        result['database_seconds'] += perf_counter() - started
    result.update(status='unchanged' if complete else 'indexed', stage='complete',
                  committed_vectors=0 if complete else len(rows))


def main() -> int:
    record = RunRecord('passage-index')
    result = {'stage': 'connect', 'committed_vectors': 0}
    try:
        with connect() as connection:
            # run the indexing process
            index_passages(connection, CORPUS_DIRECTORY, result)
    except (RuntimeError, ValueError, TypeError, KeyError, OSError, HTTPError,
            ResponseError, psycopg.Error, KeyboardInterrupt) as error:
        record.finish(error)
        result.update(status='failed', error=type(error).__name__)
        if isinstance(error, IndexingError):
            result['reason'] = str(error)
        elif isinstance(error, psycopg.Error) and error.sqlstate:
            result['sqlstate'] = error.sqlstate
        if result['committed_vectors'] is None:
            result['reason'] = 'Commit outcome is unknown. Rerun indexing to check storage.'
    else:
        record.finish()
        
    saved = record.save_result(RUN_DIRECTORY, result)
    failed = result['status'] == 'failed' or saved['record_error'] is not None
    print(json.dumps(saved, sort_keys=True), file=sys.stderr if failed else sys.stdout)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
