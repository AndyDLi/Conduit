"""Cache completed chat answers against a resolved request and deployment snapshot."""

from collections.abc import Callable
from datetime import date
from functools import cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path

from langgraph.runtime import RunControl
import psycopg
from redis import Redis, RedisError
from redis.backoff import NoBackoff
from redis.retry import Retry

from .corpus.generate import VERSIONS as CORPUS_VERSIONS
from .db.connection import configure_source_read, connect
from .embeddings import INPUT_FORMAT, MODEL_TAG
from .model import GEMINI_MODEL
from .rag_workflow import RagResponse
from .run_record import RESULT_JSON
from .seed.artifacts import VERSIONS as DATASET_VERSIONS
from .summary import Summary

ROOT = Path(__file__).resolve().parents[3]
TTL_SECONDS = 600
ANSWER_FIELDS = {
    'sql': ('sql', 'row_meaning', 'account_id', 'reference_date', 'columns', 'rows', 'truncated'),
    'summary': ('summary', 'sources', 'account_id', 'document_id', 'reference_date'),
    'rag': ('answer', 'sources', 'account_id', 'document_id', 'reference_date'),
}
logger = logging.getLogger(__name__)


def _digest(value: dict) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@cache
def _deployment_files() -> tuple[str, list[dict]]:
    backend = ROOT / 'backend'
    paths = sorted((backend / 'src' / 'conduit').rglob('*.py'))
    paths.extend(sorted((backend / 'sql').glob('*.sql')))
    paths.extend((backend / 'requirements.txt', ROOT / 'eval' / 'cases' / 'contract.txt'))
    sources = {path.relative_to(ROOT).as_posix(): path.read_text(encoding='utf-8') for path in paths}
    manifests = []
    for directory, versions in (('relational', DATASET_VERSIONS), ('documents', CORPUS_VERSIONS)):
        manifest = json.loads((ROOT / 'data' / 'seeded' / directory / 'manifest.json').read_text(encoding='utf-8'))
        if any(manifest[key] != version for key, version in versions.items()):
            raise ValueError('Unexpected data version.')
        manifests.append(manifest)
    return _digest(sources), manifests


def _serving_index(expected_count: int) -> tuple | None:
    with connect() as connection, connection.transaction():
        configure_source_read(connection)
        identities = connection.execute("""
            SELECT tableoid, model_tag, input_format, corpus_version, source_snapshot, count(*)
            FROM public.passage_embeddings
            GROUP BY tableoid, model_tag, input_format, corpus_version, source_snapshot
            LIMIT 2
        """).fetchall()
    if len(identities) == 1:
        identity, = identities
        if (identity[1:4] == (MODEL_TAG, INPUT_FORMAT, CORPUS_VERSIONS['corpus_version'])
                and identity[4] and identity[5] == expected_count):
            return identity
    return None


def _key(route: str, question: str, scope: dict, inputs: dict) -> str | None:
    revision = os.getenv('CONDUIT_CACHE_REVISION', '').strip()
    database = [os.getenv(name) for name in ('PGHOST', 'PGPORT', 'PGDATABASE')]
    gemini_key = os.getenv('GEMINI_API_KEY', '').strip()
    if not revision or not all(database) or not gemini_key or gemini_key.startswith('replace_with_'):
        return None
    if os.getenv('PGSERVICE') or os.getenv('PGHOSTADDR'):
        return None
    try:
        code, manifests = _deployment_files()
        index = None
        if route == 'rag':
            index = _serving_index(manifests[1]['counts']['document_passages'])
            if index is None:
                return None
        snapshot = dict(route=route, question=question, scope=scope, inputs=inputs, database=database,
                        revision=revision, code=code, data=manifests, models=[GEMINI_MODEL, MODEL_TAG], index=index)
        return 'conduit:chat:v1:' + _digest(snapshot)
    except (OSError, ValueError, TypeError, KeyError, psycopg.Error, RuntimeError) as error:
        logger.warning('Response cache dependency check failed (%s).', type(error).__name__)
        return None


def _validate_citations(route: str, result: dict, scope: dict) -> None:
    if route == 'summary':
        summary = Summary.model_validate_json(json.dumps(result['summary']))
        statements = [*summary.facts, *summary.concerns, *summary.actions]
    else:
        statements = RagResponse.model_validate(result['answer']).claims
    sources = result['sources']
    if not statements or not isinstance(sources, list):
        raise ValueError('Invalid cached evidence.')
    cutoff = date.fromisoformat(scope['reference_date'])
    for source in sources:
        document, number = source['document_id'], source['passage_number']
        if (source['account_id'] != scope['account_id'] or not isinstance(document, str)
                or (scope['document_id'] is not None and document != scope['document_id'])
                or type(number) is not int or number < 1 or source['citation_id'] != f'{document}:p{number}'
                or date.fromisoformat(source['source_date']) > cutoff
                or not isinstance(source['title'], str) or not isinstance(source['text'], str)):
            raise ValueError('Invalid cached citation source.')
    cited = {citation for statement in statements for citation in statement.citations}
    if cited != {source['citation_id'] for source in sources}:
        raise ValueError('Cached citations differ from their sources.')


def _decode(raw: bytes, route: str, scope: dict) -> dict:
    stored = json.loads(raw)
    json.dumps(stored, allow_nan=False, ensure_ascii=False).encode()
    answer, original = stored['answer'], stored['original']
    if answer['workflow'] != route or answer['outcome'] != 'answer':
        raise ValueError('Unexpected cached outcome.')
    result = {key: answer[key] for key in ('workflow', 'outcome', *ANSWER_FIELDS[route])}
    fields = ('account_id', 'reference_date') if route == 'sql' else ('account_id', 'document_id', 'reference_date')
    if any(result[key] != scope[key] for key in fields):
        raise ValueError('Unexpected cached scope.')
    if route == 'sql':
        columns, rows = result['columns'], result['rows']
        if (result['truncated'] is not False or not isinstance(result['sql'], str)
                or not isinstance(result['row_meaning'], str) or not isinstance(columns, list)
                or not all(isinstance(column['name'], str) for column in columns)
                or not isinstance(rows, list) or any(not isinstance(row, list) or len(row) != len(columns)
                    or any(type(cell) not in (str, int, float, bool, type(None)) for cell in row) for row in rows)):
            raise ValueError('Invalid cached SQL result.')
    else:
        _validate_citations(route, result, scope)
    original_id, execution = original['request_id'], original['execution']
    attempts = execution['generation_attempts']
    if not isinstance(original_id, str) or not original_id or not isinstance(attempts, list):
        raise ValueError('Invalid cached execution details.')
    if any(not isinstance(item['attempt_id'], str) or not item['attempt_id']
           or type(item['model_seconds']) not in (int, float, type(None))
           or (item['usage_metadata'] is not None and not isinstance(item['usage_metadata'], dict))
           for item in attempts):
        raise ValueError('Invalid cached attempt.')
    result['cache'] = dict(status='hit', original=dict(request_id=original_id, execution=execution))
    result['execution'] = dict(request_seconds=None, generation_attempts=[])
    if route == 'rag':
        result['execution']['embedding'] = dict(attempts=0, seconds=0, input_tokens=0)
    return result


def run_with_cache(
    route: str, question: str, scope: dict, inputs: dict, run: Callable[[], dict],
    *, bypass: bool, control: RunControl | None,
) -> dict:
    port_setting = os.getenv('CONDUIT_REDIS_PORT', '').strip()
    if bypass or not port_setting:
        result = run()
        return dict(result, cache=dict(status='bypassed')) if bypass else result
    key = _key(route, question, scope, inputs)
    if key is None:
        return dict(run(), cache=dict(status='bypassed'))
    try:
        port = int(port_setting)
        if not 1 <= port <= 65535:
            raise ValueError('Invalid Redis port.')
    except ValueError:
        logger.warning('Response cache port is invalid.')
        return dict(run(), cache=dict(status='unavailable'))

    with Redis(host='127.0.0.1', port=port, socket_connect_timeout=0.25, socket_timeout=0.25,
               retry=Retry(NoBackoff(), 0)) as redis:
        status = 'miss'
        try:
            if (raw := redis.get(key)) is not None:
                return _decode(raw, route, scope)
        except (RedisError, ValueError, KeyError, TypeError, RecursionError) as error:
            logger.warning('Response cache read failed (%s).', type(error).__name__)
            status = 'unavailable'

        result = run()
        if (status == 'miss' and result['outcome'] == 'answer' and not result.get('truncated')
                and not result.get('record_error') and result.get('request_id') and result.get('execution')
                and not (control and control.drain_requested)):
            try:
                answer = {field: result[field] for field in ('workflow', 'outcome', *ANSWER_FIELDS[route])}
                original = {field: result[field] for field in ('request_id', 'execution')}
                payload = RESULT_JSON.dump_python(dict(answer=answer, original=original), mode='json')
                redis.set(key, json.dumps(payload, allow_nan=False), ex=TTL_SECONDS)
            except (RedisError, ValueError, KeyError, TypeError) as error:
                logger.warning('Response cache write failed (%s).', type(error).__name__)
                status = 'unavailable'
        return dict(result, cache=dict(status=status))

