"""Invoke, configure, and validate the local Ollama LLM using LangChain."""

import os
from pathlib import Path
from time import perf_counter
from uuid import UUID
import sys
import warnings

from httpx import HTTPError, Timeout, TimeoutException
from langchain_core.messages import AIMessage
from langchain_core.tracers.langchain import get_client
from langchain_ollama import ChatOllama
from langsmith import tracing_context
from langsmith.utils import LangSmithError
from ollama import ResponseError

from .run_record import RunRecord, SETTINGS_FIELDS

MODEL = 'qwen3.5:4b-q4_K_M'
MAX_PROMPT_BYTES = 4096
RUN_DIRECTORY = Path(__file__).resolve().parents[3] / 'data' / 'runs'
SMOKE_PROMPT = 'Reply with exactly one sentence: Local inference is working.'


class InvalidModelResponse(ValueError):
    def __init__(self, response: AIMessage):
        super().__init__('Model returned an invalid or incomplete text response.')
        self.response = response


def create_model(*, read_timeout: float = 120) -> ChatOllama:
    # instantiate and configure the deterministic local ChatOllama model without reasoning or streaming
    return ChatOllama(
        model=MODEL,
        base_url='http://127.0.0.1:11434',
        num_ctx=4096,
        num_predict=128,
        temperature=0,
        seed=42,
        top_p=0.8,
        top_k=20,
        repeat_penalty=1,
        keep_alive='2m',
        reasoning=False,
        disable_streaming=True,
        validate_model_on_init=False,
        cache=False,
        client_kwargs={'timeout': Timeout(120, connect=3, read=read_timeout), 'trust_env': False},
    )


def get_tracing_mode() -> str:
    if os.environ.get('LANGSMITH_TRACING', '').strip().lower() != 'true':
        return 'disabled'
    return 'requested' if os.environ.get('LANGSMITH_API_KEY', '').strip() else 'missing_key'


def flush_traces() -> None:
    if get_tracing_mode() == 'requested':
        try:
            # safely flushes pending telemetry traces to LangSmith
            get_client().flush(timeout=3)
        except LangSmithError:
            warnings.warn('LangSmith trace delivery failed. Local inference was not repeated.', stacklevel=2)


def call_model(
    model: ChatOllama,
    prompt: str,
    *,
    record: RunRecord | None = None,
    max_prompt_bytes: int = MAX_PROMPT_BYTES,
) -> AIMessage:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('A nonblank text prompt is required.')
    if len(prompt.encode('utf-8')) > max_prompt_bytes:
        raise ValueError(f'Prompt exceeds the {max_prompt_bytes}-byte input limit. Nothing was truncated.')

    trace_mode = get_tracing_mode()
    tracing = trace_mode == 'requested'
    if trace_mode == 'missing_key':
        warnings.warn('LangSmith tracing requested without an API key. Running locally without tracing.', stacklevel=2)

    # call the model with or without tracing context
    with tracing_context(enabled=tracing):
        attempt = None
        config = None
        
        # if a run record is provided, start a new attempt and prepare the configuration
        if record is not None:
            attempt = record.start_attempt(prompt, {key: getattr(model, key) for key in SETTINGS_FIELDS})
            record.data['tracing'] = trace_mode
            config = {'run_id': UUID(attempt['attempt_id']), 'metadata': {'request_id': record.data['request_id']}}
        started = perf_counter()
        
        try:
            # call the model with the given prompt and configuration
            response = model.invoke(prompt, config=config, stream=False)
        except BaseException as error:
            if attempt is not None:
                attempt['error'] = type(error).__name__
            raise
        finally:
            # if a run record is provided, record the elapsed time for the model call
            if attempt is not None:
                attempt['model_seconds'] = perf_counter() - started
                
        # if a run record is provided, store the response text and metadata in the attempt
        if attempt is not None:
            attempt['response_text'] = response.content if isinstance(response.content, str) else None
            if response.usage_metadata is not None:
                attempt['usage_metadata'] = {
                    key: response.usage_metadata.get(key) for key in ('input_tokens', 'output_tokens', 'total_tokens')
                }
            attempt['response_metadata'] = {
                key: response.response_metadata.get(key) for key in (
                    'model',
                    'created_at',
                    'done',
                    'done_reason',
                    'total_duration',
                    'load_duration',
                    'prompt_eval_count',
                    'prompt_eval_cached_count',
                    'prompt_eval_duration',
                    'eval_count',
                    'eval_duration',
                )
            }
    
    # validate the response to ensure it is a complete, usable text answer
    if (
        not isinstance(response.content, str)
        or not response.content.strip()
        or response.response_metadata.get('done') is not True
        or response.response_metadata.get('done_reason') != 'stop'
        or response.tool_calls
        or response.invalid_tool_calls
    ):
        raise InvalidModelResponse(response)
    return response


def main() -> int:
    native = create_model()
    record = RunRecord('model-smoke')
    status = 1
    try:
        # call the model with a smoke prompt to verify local inference is working
        response = call_model(native, SMOKE_PROMPT, record=record)
        record.finish()
        print(response.model_dump_json())
        status = 0
    except TimeoutException as error:
        record.finish(error)
        print('Local model request timed out. No retry was attempted.', file=sys.stderr)
    except ConnectionError as error:
        record.finish(error)
        print('Local Ollama runtime is unavailable. Check the existing service.', file=sys.stderr)
    except ResponseError as error:
        record.finish(error)
        if error.status_code == 404:
            print('Approved model is unavailable. Check the installed model inventory.', file=sys.stderr)
        else:
            print(f'Ollama request failed (HTTP {error.status_code}). Check service logs.', file=sys.stderr)
    except InvalidModelResponse as error:
        record.finish(error)
        print('Model returned an invalid or incomplete response. No retry was attempted.', file=sys.stderr)
    except ValueError as error:
        record.finish(error)
        print('Model input or response is invalid. Check the prompt and runtime response.', file=sys.stderr)
    except HTTPError as error:
        record.finish(error)
        print('Local model transport failed. Check service availability.', file=sys.stderr)
    except BaseException as error:
        record.finish(error)
        raise
    finally:
        record.finish()
        try:
            saved = record.save(RUN_DIRECTORY)
            print(f'Local run record: {saved}', file=sys.stderr)
        except OSError:
            print('Local run record could not be saved. Check the output directory.', file=sys.stderr)
            status = 1
        flush_traces()
    return status


if __name__ == '__main__':
    sys.exit(main())
