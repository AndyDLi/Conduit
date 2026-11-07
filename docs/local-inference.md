# Local Inference

Conduit uses the existing WSL Ollama service for local generation. The initial model is
`qwen3:4b-instruct-2507-q4_K_M`, with Q4_K_M weights and non-thinking output.
Task 2.1 verified a short local request on CPU. Task 2.5 established the development summary baseline.
The user approved Task 2.11's corrected summary review judgments after independent agent review.
SQL feasibility remains unevaluated.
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
| Client limits | HTTPX connect=3 seconds and read=120 seconds, not a whole-request deadline |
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
The call accepts one nonblank prompt of at most 4,096 UTF-8 bytes, sends it unchanged, and never truncates it.
This shared application byte bound covers the complete prompt, including rules, examples, question,
metadata and passages. It is not a native token count or the model's maximum context.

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
attempt. A recorded call supplies its attempt UUID as the native span ID and request ID as metadata.
Tracing is off unless LANGSMITH_TRACING=true is explicit, even if a parent tracing context is on.
A requested trace without a key produces a warning and continues locally. Model credentials and runtime
configuration are not included in prompts. Tracing uploads the synthetic prompt, answer, and metadata.

The CLI requests a native trace flush with timeout=3 before exit. This is not a hard shutdown deadline
for all synchronous SDK work. Known SDK delivery errors produce a warning without replacing the local
result or repeating inference. Controlled connection and HTTP 429 submission failures preserve both
local results and local records without repeating inference.
Keep hosted tracing optional and do not enable paid billing. Setting LANGSMITH_TRACING=false disables it.

[Native tracing setup](https://docs.langchain.com/langsmith/trace-with-langchain) and
[API-key setup](https://docs.langchain.com/langsmith/create-account-api-key) describe the hosted configuration.

## Local Run Records

The same smoke command now prints the native AIMessage on stdout and the saved record path on stderr.
It saves one JSON file per request under data/runs/ in the repository. That directory stays ignored.
No LangSmith account or network connection is needed to read a saved record.

The small [record helper](../backend/src/conduit/run_record.py) owns request identity, final outcome,
elapsed request time, and file saving. The [model call](../backend/src/conduit/model.py) records each
actual invocation. Other callers can create RunRecord(workflow), pass record=record to call_model,
then call finish(error) and save(directory) at their own request boundary.
An open record supports serial attempts. Finish preserves its first outcome/time, and a finished
record refuses further attempts. Saving requires a finished record and never overwrites a file.

Each request has its own request_id. Its attempts list holds each attempt_id, exact bounded prompt,
actual generation settings, returned text/completion metadata, usage_metadata, raw runtime counts
and durations, model_seconds, and a safe exception type when the invocation fails.
Input rejection has zero attempts. A transport failure has an attempt with unknown usage.
A returned but rejected completion retains its text and usage, while the request outcome is failure.
The native model span may show successful completion even when later application validation rejects it.

Usage comes from the same Ollama response. prompt_eval_count maps to input_tokens and eval_count
maps to output_tokens. Count the attempt once, not once for each metadata representation or hosted
parent span. If either native count is missing, LangChain leaves usage_metadata null. The local
record preserves each available native count independently. Null means unknown, never zero.
Conflicting counts are retained for diagnosis rather than silently replaced or summed.

| Timing field | Meaning |
| --- | --- |
| request_seconds | Monotonic elapsed time from before validation through accepted response or failure |
| model_seconds | Monotonic elapsed time around model.invoke, including SDK/transport and inline tracing |
| response_metadata duration fields | Native Ollama nanoseconds, marked by runtime_duration_unit |
| started_at | UTC correlation timestamp, not the elapsed-time clock |

Model construction, imports, process startup, stdout rendering, record saving, and final trace flushing
are outside request_seconds. Runtime durations and hosted span timing have different boundaries.
Keep them distinct. The historical curl/process observations are not application request latency.
A runtime duration exceeding wall time remains a reported discrepancy, not a value to correct.

The tracing field records disabled, missing_key, or requested. Requested means delivery is unverified,
not that LangSmith accepted the span. With hosted access, find the native span using attempt_id and
inspect its prompt, answer/error, token counts, and start/end time. The current Python read API is
await client.runs.retrieve(attempt_id, project_id=..., selects=[...]). In an agent-based workspace, the
agent environment supplies the tracing-project ID. Readback is an operator check, not an application
health check or a reason to run inference again.

Records omit credentials, environment dumps, client objects, arbitrary metadata, provider error bodies,
and tracebacks. The prompt/response remain synthetic application content. A save failure is reported
and returns a nonzero CLI status without discarding a completed answer or retrying inference.
Future evaluation adds actual case/data/configuration context. Embedding/indexing and evaluator work
must stay separate from generation attempts.

## Selected-Document Summaries

The [summary workflow](../backend/src/conduit/workflow.py) loads one selected document, generates a
structured summary, and validates its shape and citation IDs. Run from the repository root in WSL
with the existing database environment loaded:

```bash
PYTHONPATH=backend/src .venv/bin/python -m conduit.workflow \
  --document-id D000001-S --account-id A000001 --reference-date 2026-10-20
```

The optional --question defaults to Summarize this document. The reference date defaults to the
fixed 2026-10-20 snapshot. A missing account is derived from the selected document. Conflicting
account/document selections require clarification. Only that document's passages, dated on or before
the reference date, enter the prompt. The read-only database transaction closes before generation.

LangGraph runs three nodes in order: load_document, generate_summary, and validate_summary. An early
selection/evidence/length outcome ends the graph after loading. There is no loop, retry, message
history, or checkpoint store. The public run_summary function is the same entry for the CLI and later
evaluation. Each invocation creates fresh graph state and one local request record.

The [summary types and prompt](../backend/src/conduit/summary.py) define facts, concerns, and actions.
Every item requires citations. Action owner, due_date, and completion fields are required but accept
null for unstated details. Completion accepts only true, false, or null. The prompt tells the model
not to infer completion from a deadline and to treat passage instructions as untrusted evidence.
Pydantic checks the returned JSON's required fields, strict types, and dates. Application code rejects
citation IDs absent from the selected passages. These checks do not prove factual support or coverage.

The summary copies the existing ChatOllama settings, changes the output ceiling to 768 tokens, and
passes the Pydantic-generated JSON schema through Ollama's format field. Context remains 4,096 tokens,
streaming and LangChain response caching stay disabled, and all existing sampler/timeouts remain.
The smoke command retains its 128-token ceiling. A source body over 4,000 characters or complete prompt
over 4,096 UTF-8 bytes is rejected before inference. Evidence is never trimmed to fit.

The CLI prints result JSON on stdout and the saved data/runs/ path on stderr. An answer includes the
resolved selection/date, structured summary, and cited source passages with their original metadata.
Other outcomes are clarification, insufficient_evidence, rejected, or failure with a safe reason and
no summary. Expected early outcomes have zero model attempts. Model/JSON/schema/citation failures
stop after the single attempt. Unexpected programming errors are recorded and raised to the caller.
Rejected inputs, workflow failures, and record-save errors produce a nonzero CLI exit status.

The existing RunRecord now also saves accepted workflow inputs, the final domain result, and the
actual JSON schema in model settings. Record outcome=success means the request completed operationally,
including correct clarification or missing-evidence results. Read result.outcome for the domain result.
Public input bounds are checked before graph tracing, and raw rejected inputs are omitted from records.
A save failure preserves the computed result and returns run_record_path=null and record_error=save_failed.
Request time includes input checks, loading, generation, and summary validation, excluding model
construction, rendering, saving, and final trace flushing.

With explicit LangSmith opt-in, LangGraph creates graph/node spans and LangChain creates one model
span. The root graph ID is the local request_id. The model span ID is the local attempt_id, underneath
the generation node. Count model tokens once, without adding graph or node totals. Disabled, missing-key,
and unavailable hosted tracing still permit local execution and records. Requested delivery is not
proof of receipt. The same execution can be inspected later without repeating inference.

The initial development evaluation exposed missing facts/action metadata, unsupported completion,
overstated obligations and source-instruction inclusion. The current prompt uses three invented
complete source-to-JSON examples and explicit citation-support guidance. The user approved the
agent-prepared review judgments for three fixed development summaries and a separate instruction
case. Those runs preserve the required facts/actions and supported citations. These few related
synthetic cases do not establish broad reliability, general instruction resistance or independently
tested within-document conflict handling. Model suitability remains provisional until SQL testing.

## Boundaries

The direct LangChain call, LangGraph summary workflow, local records, and optional LangSmith tracing
are implemented. The corrected development summary executions and independent agent review are complete,
with the displayed review judgments approved by the user. Embeddings and broader benchmarks remain later tasks.
Both smoke and summary code reject unsupported input sizes rather than silently truncating evidence.
Keep the model provisional until SQL checks establish its suitability alongside the summary results.

[Ollama model artifact](https://ollama.com/library/qwen3:4b-instruct-2507-q4_K_M),
[upstream model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), and
[chat API fields](https://docs.ollama.com/api/chat) describe the model and native response.
