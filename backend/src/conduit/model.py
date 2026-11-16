"""Invoke and validate hosted models through LangChain."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from uuid import UUID
import warnings

from google.genai.errors import APIError as GoogleAPIError
from httpx import HTTPError, Response, TimeoutException
from langchain_core.messages import AIMessage
from langchain_core.tracers.langchain import get_client
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from langgraph.errors import GraphDrained
from langgraph.runtime import RunControl
from langsmith import tracing_context
from langsmith.utils import LangSmithError

from .run_record import RunRecord

GEMINI_MODEL = 'gemini-4-hydrogen'
MAX_PROMPT_BYTES = 16 * 1024
MAX_GENERATION_ATTEMPTS = 2
RUN_DIRECTORY = Path(__file__).resolve().parents[3] / 'data' / 'runs'
SMOKE_PROMPT = 'Reply with exactly one sentence: Hosted inference is working.'
ChatModel = ChatGoogleGenerativeAI
_chat_control: ContextVar[RunControl | None] = ContextVar('chat_control', default=None)


class InvalidModelResponse(ValueError):
    def __init__(self):
        super().__init__('Model returned an invalid or incomplete text response.')


class ProviderFailure(RuntimeError):
    def __init__(self, reason: str, *, retry_after: int | None = None):
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after

    def result(self, workflow: str) -> dict:
        result = dict(workflow=workflow, outcome='failure', reason=self.reason)
        if self.retry_after is not None:
            result['retry_after'] = self.retry_after
        return result


def provider_failure(error: Exception, stage: str) -> ProviderFailure:
    if isinstance(error.__cause__, GoogleAPIError):
        error = error.__cause__
    status = getattr(error, 'status_code', None) or getattr(error, 'code', None)
    
    # handle rate limiting and quota exhaustion errors with retry information
    if status == 429:
        details = getattr(error, 'details', None) or getattr(error, 'body', None) or {}
        details = details.get('error', details) if isinstance(details, dict) else {}
        items = (details.get('details') or ()) if isinstance(details, dict) else ()
        violations = [
            violation for item in items if isinstance(item, dict) for violation in (item.get('violations') or ())
        ]
        daily = any('perday' in str(item.get('quotaId', '')).lower() for item in violations if isinstance(item, dict))
        headers = getattr(getattr(error, 'response', None), 'headers', None) or {}
        delay = headers.get('retry-after', '')
        retry_after = int(delay) if delay.isascii() and delay.isdecimal() and len(delay) <= 9 else None
        if retry_after is None:
            for item in items:
                if not isinstance(item, dict) or item.get('@type') != 'type.googleapis.com/google.rpc.RetryInfo':
                    continue
                match = re.fullmatch(r'([0-9]{1,9})(?:\.([0-9]{1,9}))?s', str(item.get('retryDelay')))
                if match:
                    retry_after = int(match[1]) + bool((match[2] or '').strip('0'))
                    break
        return ProviderFailure(
            f'{stage}_daily_quota_exhausted' if daily else f'{stage}_rate_limited',
            retry_after=retry_after,
        )
    
    if status in (401, 403):
        return ProviderFailure(f'{stage}_authentication_failed')
    if isinstance(error, TimeoutException):
        return ProviderFailure(f'{stage}_timeout')
    if isinstance(error, (HTTPError, ConnectionError)):
        return ProviderFailure(f'{stage}_transport_failed')
    return ProviderFailure(f'{stage}_provider_failed')


@contextmanager
def chat_model_streaming(control: RunControl) -> Iterator[None]:
    token = _chat_control.set(control)
    try:
        yield
    finally:
        _chat_control.reset(token)


def _check_chat_drain(control: RunControl | None) -> None:
    if control is not None and control.drain_reason is not None:
        raise GraphDrained(control.drain_reason)


class _Gemini(ChatGoogleGenerativeAI):
    """Normalize SDK failures before LangChain records the attempt."""

    def _generate(self, *args, **kwargs):
        try:
            result = super()._generate(*args, **kwargs)
        except (GoogleAPIError, ChatGoogleGenerativeAIError, HTTPError, ConnectionError) as error:
            raise provider_failure(error, 'generation') from None
        except (ValueError, TypeError):
            raise InvalidModelResponse() from None
        if not result.generations:
            raise InvalidModelResponse()
        return result

    def _stream(self, *args, **kwargs):
        control = _chat_control.get()
        try:
            with closing(super()._stream(*args, **kwargs)) as chunks:
                while True:
                    _check_chat_drain(control)
                    chunk = next(chunks, None)
                    _check_chat_drain(control)
                    if chunk is None:
                        return
                    yield chunk
        except (GoogleAPIError, ChatGoogleGenerativeAIError, HTTPError, ConnectionError) as error:
            raise provider_failure(error, 'generation') from None
        except (ValueError, TypeError, IndexError):
            raise InvalidModelResponse() from None


def create_model(*, response_hook: Callable[[Response], None] | None = None) -> ChatModel:
    key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not key or key.startswith('replace_with_'):
        raise ProviderFailure('generation_authentication_failed')
    return _Gemini(
        model=GEMINI_MODEL, api_key=key, vertexai=False, timeout=120, max_retries=1,
        thinking_level='low', cache=False, disable_streaming=response_hook is None,
        client_args={'event_hooks': {'response': [response_hook]}} if response_hook is not None else None,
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


def _invoke(
    model: ChatModel, prompt: str, schema: dict | None, max_tokens: int, record: RunRecord,
) -> AIMessage:
    options = {'max_output_tokens': max_tokens, 'automatic_continuation': False}
    if schema is not None:
        options.update(response_mime_type='application/json', response_json_schema=schema)

    # start the attempt before sending the prompt so quota failures count toward the request limit
    attempt = record.start_attempt(prompt, {
        'provider': 'gemini', 'model': model.model, 'max_tokens': max_tokens,
    })
    config = {'run_id': UUID(attempt['attempt_id']), 'metadata': {'request_id': record.data['request_id']}}
    started = perf_counter()
    try:
        # call the model with the given prompt and configuration
        response = model.invoke(prompt, config=config, **options)
    except (GoogleAPIError, ChatGoogleGenerativeAIError, HTTPError, ConnectionError) as error:
        failure = provider_failure(error, 'generation')
        attempt['error'] = failure.reason
        raise failure from None
    except ProviderFailure as error:
        attempt['error'] = error.reason
        raise
    except InvalidModelResponse:
        attempt['error'] = 'invalid_model_response'
        raise
    except (ValueError, TypeError):
        attempt['error'] = 'invalid_model_response'
        raise InvalidModelResponse() from None
    except BaseException as error:
        attempt['error'] = type(error).__name__
        raise
    finally:
        attempt['model_seconds'] = perf_counter() - started

    # extract the finish reason and record the response text, usage, and metadata
    finish = response.response_metadata.get('finish_reason')
    finish = getattr(finish, 'name', finish)
    attempt['response_text'] = response.text
    attempt['usage_metadata'] = response.usage_metadata
    attempt['response_metadata'] = {'finish_reason': finish}
    if finish in ('SAFETY', 'BLOCKLIST', 'PROHIBITED_CONTENT', 'RECITATION', 'content_filter') or (
        response.additional_kwargs.get('refusal')
        or (response.response_metadata.get('prompt_feedback') or {}).get('block_reason') not in (None, 0, '', 'BLOCK_REASON_UNSPECIFIED')
    ):
        attempt['error'] = 'generation_refused'
        raise ProviderFailure('generation_refused')
    
    # validate the response is a complete, usable text output
    if (
        finish not in ('STOP', 'stop')
        or not response.text.strip()
        or response.tool_calls
        or response.invalid_tool_calls
        or 'function_call' in response.additional_kwargs
    ):
        attempt['error'] = 'invalid_model_response'
        raise InvalidModelResponse()
    return response.model_copy(update={'content': response.text})


def call_model(
    model: ChatModel | None,
    prompt: str,
    *,
    record: RunRecord | None = None,
    schema: dict | None = None,
    max_tokens: int = 1024,
) -> AIMessage:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('A nonblank text prompt is required.')
    if len(prompt.encode('utf-8')) > MAX_PROMPT_BYTES:
        raise ValueError(f'Prompt exceeds the {MAX_PROMPT_BYTES}-byte input limit. Nothing was truncated.')

    record = record if record is not None else RunRecord('model')
    used = len(record.data['attempts'])
    if used >= MAX_GENERATION_ATTEMPTS:
        raise ProviderFailure('generation_budget_exhausted')
    trace_mode = get_tracing_mode()
    record.data['tracing'] = trace_mode
    if trace_mode == 'missing_key':
        warnings.warn('LangSmith tracing requested without an API key. Running without tracing.', stacklevel=2)

    # call the model with or without tracing context
    with tracing_context(enabled=trace_mode == 'requested'), ExitStack() as cleanup:
        control = _chat_control.get()
        _check_chat_drain(control)
        if model is None:
            if control is None:
                model = create_model()
            else:
                # The SDK leaves the HTTP response open when streaming ends early.
                def close_after_call(response: Response) -> None:
                    cleanup.callback(response.close)

                model = create_model(response_hook=close_after_call)
                cleanup.callback(model.client.close)
        return _invoke(model, prompt, schema, max_tokens, record)


def main() -> int:
    record = RunRecord('model-smoke')
    status = 1
    try:
        # call the model with a smoke prompt to verify hosted inference is working
        response = call_model(None, SMOKE_PROMPT, record=record)
        record.finish()
        print(response.text)
        status = 0
    except (ProviderFailure, ValueError) as error:
        record.finish(error)
        print(str(error), file=sys.stderr)
    except BaseException as error:
        record.finish(error)
        raise
    finally:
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
