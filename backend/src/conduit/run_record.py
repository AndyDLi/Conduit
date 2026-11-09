"""Track local execution metadata, model configuration parameters, multi-attempt prompt histories,
performance durations, and error states for a workflow request as a JSON file."""

from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from pydantic import TypeAdapter

RESULT_JSON = TypeAdapter(dict)

SETTINGS_FIELDS = (
    'model', 'num_ctx', 'num_predict', 'temperature', 'seed', 'top_p', 'top_k',
    'repeat_penalty', 'keep_alive', 'reasoning', 'disable_streaming', 'cache', 'format',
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
            'runtime_duration_unit': 'nanoseconds',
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

    def save_result(self, directory: Path, result: dict) -> dict:
        # inject the workflow's final result dictionary into the RunRecord
        self.data['result'] = RESULT_JSON.dump_python(result, mode='json')
        path, record_error = None, None
        try:
            path = str(self.save(directory))
        except OSError:
            record_error = 'save_failed'
        return dict(result, request_id=self.data['request_id'], run_record_path=path, record_error=record_error)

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
