"""Call the approved local generation model through LangChain."""

import os
import sys
import warnings

from httpx import HTTPError, Timeout, TimeoutException
from langchain_core.messages import AIMessage
from langchain_core.tracers.langchain import get_client
from langchain_ollama import ChatOllama
from langsmith import tracing_context
from langsmith.utils import LangSmithError
from ollama import ResponseError

MODEL = 'qwen3:4b-instruct-2507-q4_K_M'
MAX_PROMPT_BYTES = 2048
SMOKE_PROMPT = 'Reply with exactly one sentence: Local inference is working.'


class InvalidModelResponse(ValueError):
    def __init__(self, response: AIMessage):
        super().__init__('Model returned an invalid or incomplete text response.')
        self.response = response


def create_model() -> ChatOllama:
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
        disable_streaming=True,
        validate_model_on_init=False,
        cache=False,
        client_kwargs={'timeout': Timeout(120, connect=3), 'trust_env': False},
    )


def call_model(model: ChatOllama, prompt: str) -> AIMessage:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('A nonblank text prompt is required.')
    if len(prompt.encode('utf-8')) > MAX_PROMPT_BYTES:
        raise ValueError(f'Prompt exceeds the {MAX_PROMPT_BYTES}-byte input limit. Nothing was truncated.')
    
    # warn if tracing is requested but no API key is set: default to running locally without tracing
    tracing = os.environ.get('LANGSMITH_TRACING', '').strip().lower() == 'true'
    if tracing and not os.environ.get('LANGSMITH_API_KEY', '').strip():
        warnings.warn('LangSmith tracing requested without an API key. Running locally without tracing.', stacklevel=2)
        tracing = False
    
    # call the model with or without tracing context
    with tracing_context(enabled=tracing):
        response = model.invoke(prompt, stream=False)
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
    try:
        response = call_model(create_model(), SMOKE_PROMPT)
        print(response.model_dump_json())
        return 0
    except TimeoutException:
        print('Local model request timed out. No retry was attempted.', file=sys.stderr)
    except ConnectionError:
        print('Local Ollama runtime is unavailable. Check the existing service.', file=sys.stderr)
    except ResponseError as error:
        if error.status_code == 404:
            print('Approved model is unavailable. Check the installed model inventory.', file=sys.stderr)
        else:
            print(f'Ollama request failed (HTTP {error.status_code}). Check service logs.', file=sys.stderr)
    except InvalidModelResponse:
        print('Model returned an invalid or incomplete response. No retry was attempted.', file=sys.stderr)
    except ValueError:
        print('Model input or response is invalid. Check the prompt and runtime response.', file=sys.stderr)
    except HTTPError:
        print('Local model transport failed. Check service availability.', file=sys.stderr)
    finally:
        if (
            os.environ.get('LANGSMITH_TRACING', '').strip().lower() == 'true'
            and os.environ.get('LANGSMITH_API_KEY', '').strip()
        ):
            try:
                get_client().flush(timeout=3)
            except LangSmithError:
                warnings.warn('LangSmith trace delivery failed. Local inference was not repeated.', stacklevel=2)
    return 1


if __name__ == '__main__':
    sys.exit(main())
