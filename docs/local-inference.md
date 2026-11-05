# Local Inference

Conduit uses the existing WSL Ollama service for local generation. The initial model is
`qwen3:4b-instruct-2507-q4_K_M`, with Q4_K_M weights and non-thinking output.
Task 2.1 verified a short local request on CPU. Summary quality and SQL feasibility remain unmeasured.
Smoke measurements and verification evidence remain in local, ignored task records.

## Approved Setup

| Setting | Value |
| --- | --- |
| Placement | Ubuntu-24.04 under WSL, existing systemd service |
| Runtime verified | Ollama 0.32.0 |
| Endpoint | http://127.0.0.1:11434 |
| Model | qwen3:4b-instruct-2507-q4_K_M |
| Resolved digest | 0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0 |
| Observed parameter count | 4,022,468,096 from /api/show |
| Artifact size | 2,497,293,803 bytes, approximately 2.5 GB |
| Active smoke context | 4,096 tokens |
| Smoke output ceiling | 128 tokens |
| Request overrides | temperature=0, seed=42, stream=false, keep_alive=2m |
| Model sampler defaults | top_p=0.8, top_k=20, repeat_penalty=1, model-defined stop tokens |
| Client limits | Three-second connection timeout, 120-second total timeout |
| Concurrency | One generation at a time, existing OLLAMA_NUM_PARALLEL=1 |
| Observed execution | 100% CPU, no GPU offload |

The upstream model advertises a 262,144-token context. That is not the active allocation used here.
Use explicit request settings and recheck memory before inference. WSL is currently capped at 8 GB
and four processors. The integrated GPU shares system memory and is not additional dedicated RAM.
The downloaded artifact size is not the model's loaded memory requirement.

The initial model is a compact text-only baseline. Its non-thinking output avoids a separate generated
reasoning section. Phi-4-mini and newer Qwen models remain possible comparison candidates, not installed
fallbacks. No automatic model switching is configured. Any additional download needs approval.

## Startup and Smoke Request

Run these commands from WSL. The service and approved model are already installed.

```bash
cd /home/andyd/Conduit
systemctl is-active ollama
ollama --version
ollama list
ollama ps
```

If the service is inactive, start the existing service with `sudo systemctl start ollama`.
Do not launch a second server on the same port. To fetch the approved artifact on another authorized
setup, use `ollama pull qwen3:4b-instruct-2507-q4_K_M` and compare the resolved digest with this record.
A tag can change, so a different digest needs a recorded version review before comparisons.

Wait for ollama ps to list no loaded models before labeling the next request a first-load request.
This does not clear filesystem caches. Confirm no other generation is active, then run:

```bash
curl --fail-with-body --silent --show-error \
  --connect-timeout 3 --max-time 120 \
  --header 'Content-Type: application/json' --data-binary @- \
  --write-out '\nclient_seconds=%{time_total} http_status=%{http_code}\n' \
  http://127.0.0.1:11434/api/chat <<'JSON'
{
  "model": "qwen3:4b-instruct-2507-q4_K_M",
  "messages": [{"role": "user", "content": "Reply with exactly one sentence: Local inference is working."}],
  "stream": false,
  "keep_alive": "2m",
  "options": {"num_ctx": 4096, "num_predict": 128, "temperature": 0, "seed": 42}
}
JSON
```

Expect HTTP 200, a sensible nonempty assistant answer, `done=true`, and `done_reason=stop`.
A timeout, HTTP error, or output-length stop is a failed smoke check. Do not silently retry it.
Repeat the identical command once within two minutes for a warm observation. Prompt reuse can affect
that repeat, so preserve the distinction from the first-load request.

While retained, inspect the actual processor, context, reported loaded size, and available WSL memory:

```bash
ollama ps
curl --fail --silent --show-error --max-time 5 http://127.0.0.1:11434/api/ps
free -b
```

Keep `prompt_eval_count` and `eval_count` as runtime-reported token counts.
Native duration fields use nanoseconds. Curl's `client_seconds` measures its HTTP operation in seconds.
These clocks and timing boundaries may disagree. Record both without rewriting either.
Task 2.3 owns reconciliation with application tracing.
Memory samples are observations, not peak memory measurements. The model expires after two idle minutes.

## Unavailable Endpoint

Confirm an unused local port before the failure check:

```bash
ss -ltn '( sport = :11435 )'
```

With no listener listed, repeat the same smoke command with port 11435 instead of 11434.
Expect curl exit 7, a visible connection error, HTTP status 000, and no answer.
This simulates an unavailable endpoint without stopping the real service.
It does not implement application error handling, which belongs to Task 2.2.

## LangChain Call

The reusable implementation is [model.py](../backend/src/conduit/model.py).
Create one ChatOllama instance with create_model() and reuse call_model(model, prompt) for serial calls.
The factory fixes the approved model, context, sampler, output ceiling, cache policy, and native HTTP timeouts.
The call accepts one nonblank prompt of at most 2,048 UTF-8 bytes, sends it unchanged, and never truncates it.
This is a conservative single-message smoke bound, not a native token count or future summary limit.

Run the smoke entry point from WSL:

```bash
cd /home/andyd/Conduit
set -a
source backend/.env
set +a
PYTHONPATH=backend/src .venv/bin/python -m conduit.model
```

Python reads the process environment. It does not load the private file automatically.
The command sends the same short confirmation prompt as Task 2.1 through LangChain and prints the native
AIMessage as JSON, including usage_metadata and response_metadata. Missing usage stays null/unknown.
Completion requires nonblank text, done=true, done_reason=stop, and no tool calls.
Rejected returned messages retain their metadata on InvalidModelResponse.response.

Invalid input is rejected before the model request. Timeout, unavailable model/service, malformed
native payload, and invalid/incomplete completion produce a nonzero CLI result with a concise error.
There are no application retries, automatic model downloads, or model switches.
HTTPX connect=3 and read=120 are network-operation limits, not a hard whole-request deadline.
Streaming is explicitly disabled at both the LangChain and native request boundaries.

## Optional Native LangSmith Tracing

Use the existing LangSmith workspace and its registered Conduit destination.
Keep the key only in the ignored backend/.env file. The tracked
[environment example](../backend/.env.example) leaves tracing disabled and documents the optional settings.

For an agent-based workspace, configure these values privately:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY='your-private-key'
LANGSMITH_AGENT_ID='your-registered-agent-id'
LANGSMITH_AGENT_ENVIRONMENT=local
```

For a project-based workspace, replace the two agent variables with
LANGSMITH_PROJECT=conduit-development. Do not combine destination styles.
Use LANGSMITH_ENDPOINT for a non-default region and LANGSMITH_WORKSPACE_ID when the key requires it.

The call uses native tracing_context and LangChain's model span. It adds no duplicate decorated model
attempt. Tracing is off unless LANGSMITH_TRACING=true is explicit, even if a parent tracing context is on.
A requested trace without a key produces a warning and continues locally. Model credentials and runtime
configuration are not included in prompts. Tracing uploads the synthetic prompt, answer, and metadata.

The CLI requests a native trace flush with timeout=3 before exit. This is not a hard shutdown deadline
for all synchronous SDK work. Known SDK delivery errors produce a warning without replacing the local
result or repeating inference. Task 2.3 owns full outage/quota checks and timing reconciliation.
Keep hosted tracing optional and do not enable paid billing. Setting LANGSMITH_TRACING=false disables it.

[Native tracing setup](https://docs.langchain.com/langsmith/trace-with-langchain) and
[API-key setup](https://docs.langchain.com/langsmith/create-account-api-key) describe the hosted configuration.

## Boundaries

The direct LangChain call and optional native tracing are implemented. LangGraph, embeddings, and benchmarks remain later tasks.
The smoke output ceiling does not define the later summary budget. Workflow code must reject unsupported
input sizes rather than silently truncating evidence. Keep the model provisional until development
summary and SQL checks establish its suitability.

[Ollama model artifact](https://ollama.com/library/qwen3:4b-instruct-2507-q4_K_M),
[upstream model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), and
[chat API fields](https://docs.ollama.com/api/chat) describe the model and native response.
