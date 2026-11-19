"""Track local execution metadata, model configuration parameters, multi-attempt prompt histories,
performance durations, and error states for a workflow request as a JSON file."""

from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from pydantic import TypeAdapter

RESULT_JSON = TypeAdapter(dict)
ANSWER_FIELDS = {
    'sql': ('sql', 'row_meaning', 'account_id', 'reference_date', 'columns', 'rows', 'truncated'),
    'summary': ('summary', 'sources', 'account_id', 'document_id', 'reference_date'),
    'rag': ('answer', 'sources', 'account_id', 'document_id', 'reference_date'),
}

SETTINGS_FIELDS = (
    'provider', 'model', 'max_tokens',
)


class RunRecord:
    def __init__(self, workflow: str):
        # start a high-precision timer to measure total execution time and set up the initial RunRecord
        self._started = perf_counter()
        self.data = {
            'request_id': str(uuid4()),
            'workflow': workflow,
            'started_at': datetime.now(timezone.utc).isoformat(),
            'request_seconds': None,
            'outcome': None,
            'error': None,
            'tracing': 'disabled',
            'attempts': [],
        }

    def start_attempt(self, prompt: str, settings: dict) -> dict:
        if self.data['outcome'] is not None:
            raise RuntimeError('Cannot reuse a finished request record.')
        
        # create a sub-record attempt with the relevant information and append it to the attempts list
        attempt = {
            'attempt_id': str(uuid4()),
            'prompt': prompt,
            'settings': {key: settings[key] for key in SETTINGS_FIELDS if key in settings},
            'response_text': None,
            'response_metadata': None,
            'usage_metadata': None,
            'model_seconds': None,
            'error': None,
        }
        self.data['attempts'].append(attempt)
        return attempt

    def finish(self, error: BaseException | None = None, *, error_type: str | None = None):
        # finalize the RunRecord with the total request duration, error type, and outcome status
        if self.data['outcome'] is None: # the request record can only be finalized once
            self.data['request_seconds'] = perf_counter() - self._started
            self.data['error'] = type(error).__name__ if error is not None else error_type
            self.data['outcome'] = 'success' if self.data['error'] is None else 'failure'

    def save_result(self, directory: Path, result: dict, *, include_execution: bool = False) -> dict:
        # inject the workflow's final result dictionary into the RunRecord
        self.data['result'] = RESULT_JSON.dump_python(result, mode='json')
        path, record_error = None, None
        try:
            path = str(self.save(directory))
        except OSError:
            record_error = 'save_failed'
        saved = dict(result, request_id=self.data['request_id'], run_record_path=path, record_error=record_error)
        
        # if requested, include the execution metadata in the saved result dictionary
        if include_execution:
            fields = ('attempt_id', 'model_seconds', 'usage_metadata')
            saved['execution'] = dict(
                request_seconds=self.data['request_seconds'],
                generation_attempts=[{key: attempt[key] for key in fields} for attempt in self.data['attempts']],
            )
            if (retrieval := self.data.get('retrieval')) is not None:
                saved['execution']['embedding'] = retrieval['embedding']
                saved['execution']['retrieval'] = {key: retrieval[key] for key in ('seconds', 'reference_date', 'sources')}
        return saved

    def save(self, directory: Path) -> Path:
        # write the RunRecord to a JSON file in the specified directory
        if self.data['outcome'] is None:
            raise RuntimeError('Only a finished request record can be saved.')
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / (self.data['request_id'] + '.json')
        with target.open('x', encoding='utf-8', newline='\n') as output:
            json.dump(self.data, output, ensure_ascii=False, indent=2)
            output.write('\n')
        return target
