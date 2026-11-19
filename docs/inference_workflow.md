# Inference Workflow

Conduit has separate LangGraph entry points for selected-document summaries, standalone SQL, and
cited RAG. LangChain calls the hosted generation models, and LangSmith exposes the graph, node, and model spans for inspection.

## LangGraph Workflows

### Selected-Document Summary

`SummaryState` carries the question, document/account selection, reference date, loaded evidence, prompt, response text and final result. Every request gets fresh state and a local request record.

```mermaid
flowchart LR
    L[load_document] --> G[generate_summary] --> V[validate_summary] --> E[END]
    L -->|selection, evidence or length outcome| E
```

1. **Load Evidence.** Resolve the document within its account and reference date. Missing selection or conflicting account/document IDs need clarification. Build the bounded prompt here. Missing evidence or excessive input ends the graph before inference.
2. **Generate.** Send the prepared prompt and structured JSON schema through the shared generation path.
3. **Validate.** Parse the JSON, check required fields/types/dates and reject citations outside the selected passages. Return facts, concerns, actions and cited source text.

Final outcomes are answer, clarification, insufficient_evidence, rejected or failure. The graph has no retry loop, message history or checkpoint store.

### Standalone SQL

`run_sql()` takes a question, an optional account ID, and a reference date that defaults to the
data snapshot. The model uses the approved tables and business rules to propose one query or ask
for clarification. Conduit validates the query before connecting as the restricted PostgreSQL
reader. An empty result still counts as an answer and keeps its column metadata.
[SQL workflow](../backend/src/conduit/sql_workflow.py)

An undefined column or grouping error allows one repair if a generation attempt remains. The model gets the original context, failed SQL, and a fixed hint. The revised query goes through the same checks. If the model states both contract and account value as possible bases for a threshold, Conduit can turn that clarification
into a direct question. The run record keeps the raw reply.

SQL and repair use the shared 16 KiB UTF-8 prompt limit. SQL allows up to 1,024 output tokens
per attempt. Hydrogen has a 120-second request timeout.

### Standalone Cited RAG

[`run_rag()`](../backend/src/conduit/rag_workflow.py) takes a question, an account ID or document
ID, and a reference date that defaults to the data snapshot. A selected document can identify its
account. The graph uses the same scope checks as standalone retrieval.

1. **Retrieve.** Rank up to 12 eligible passages. Clarification, missing evidence, invalid input, or
   retrieval failure ends the request before generation. Build a prompt from the full set of ranked
   passages, their citation IDs, and their dates. A prompt over 16 KiB returns
   `prompt_too_long`.
2. **Generate.** Use the shared LangChain generation path with a 1,536-token output limit.
   Ask for short cited claims and evidence gaps. The prompt marks passage text as untrusted
   and asks the model to distinguish dated changes from unresolved conflicts.
3. **Validate.** Parse the structured response and check each citation against the supplied
   passages. An empty claim list returns `insufficient_evidence`. A valid answer includes the
   claims, any missing evidence, and the original cited excerpts with titles and source dates.
   Invalid output returns a failure. Human review compares each claim with its excerpts to check
   factual support and coverage.

## Local HTTP Service

- `GET /health` checks that the API is running without contacting PostgreSQL or Gemini.
- `POST /sql` returns the executed query, typed rows, ordered columns, filters, and a short explanation
  of what the rows mean and whether the result was truncated.
- `POST /summary` returns facts, concerns, actions, and cited passages. If `document_id` is missing,
  it asks the caller to select a document.
- `POST /rag` returns cited claims and any evidence gaps in `answer`, along with the original
  cited excerpts in `sources` and the resolved scope.

All three POST routes take a nonblank `question` of up to 2,000 characters and optional
`account_id` and `reference_date`. Summary and RAG also accept `document_id`. Selection IDs
can be up to 64 characters. Dates use `YYYY-MM-DD` and default to the 2026-10-20 snapshot in
America/New_York.

The `outcome` field distinguishes answers, clarifications, and insufficient evidence (200) from
rejections (422) and failures (500). Provider limits return 429, with a generation or embedding
reason and a readable message. A reliable retry delay appears in the `Retry-After` header.
The API runs one workflow at a time and returns 503 with `inference_busy` when another is running. Use `request_id` to find the record under `data/runs/`. If the save fails, `record_error` reports it alongside the outcome.

### Run the Local Chat

Start the seeded PostgreSQL service before opening the account and document selectors. From the
repository root, load the private backend settings and start FastAPI in one terminal.

```bash
set -a
source backend/.env
set +a
PYTHONPATH=backend/src .venv/bin/python -m uvicorn conduit.api:app --host 127.0.0.1 --port 8000
```

In another terminal, use Node.js 22.18 or newer and npm from the checkout environment.

```bash
cd frontend
npm ci
npm run dev
```

Open [Conduit](http://127.0.0.1:3000). The browser connects to FastAPI at `http://127.0.0.1:8000`.
If you change the API port, set `NEXT_PUBLIC_CONDUIT_API_URL` in `frontend/.env.local`.
If you change the frontend port, set `CONDUIT_FRONTEND_ORIGIN` in `backend/.env` to its exact origin.
The browser keeps the transcript and bounded follow-up context in memory. **New chat** clears
both and restores the snapshot date.

### Streaming Chat

`POST /chat` accepts a `question`, optional current selections, an optional `context` from the
previous turn, and an optional `reset` flag. Current selections take priority. Pass the terminal
result's `context` back on the next turn. Invalid requests return HTTP 422. A workflow already
running returns HTTP 503 with `inference_busy`.

An accepted request returns HTTP 200 with `application/x-ndjson`. Read one JSON object per line
until a terminal event arrives:

| `type` | Fields and use |
| --- | --- |
| `progress` | `stage` names a completed graph step, such as `resolve_context`, `retrieve_passages`, or `repair_sql`. |
| `delta` | `text` is provisional summary or RAG output. Gemini produces structured JSON, so fragments may end mid-field. Render previews as plain text. |
| `final` | `result` holds the validated answer, clarification, insufficient evidence, or rejection, with next-turn context. |
| `error` | `result` holds the failure reason and any available context, execution details, or `retry_after` seconds. |

Replace the preview and its citations with the terminal result. If the connection closes before
`final` or `error`, clear the preview and mark the request interrupted. Display citation links
from the final answer's `sources`. SQL streams stages and returns the executed query and typed
rows with the final answer. SQL decimals and dates are strings, null remains null, and streamed
integer cells outside JavaScript's safe integer range are decimal strings with their original
PostgreSQL column type metadata.

When available, `result.execution` reports each generation attempt once with its ID, model
duration, and provider usage. A SQL repair can add one attempt. Unknown usage is null.
RAG reports query embedding metrics separately. Its `execution.retrieval` includes the retrieval
duration in seconds, the reference date, and references to the retrieved passages. The execution
panel uses these references for passages considered by retrieval. Inline citations link to the
passages cited in the validated answer.

The execution panel shows browser wait from submission through the parsed terminal event.
Workflow duration comes from the local run record and excludes response delivery. Use `request_id`
to find the record. On a cache hit, the panel displays the original request ID and metrics from
`cache.original` alongside the current request's counts. Context resolution still runs. A RAG hit
also checks the serving index in PostgreSQL. The hit makes zero generation and query-embedding calls.

Disconnect signals the graph to stop before its next step. A blocking read can take until its
transport timeout to unwind. Conduit releases the shared inference slot when the worker has
closed its resources.

### Optional Local Response Cache

To enable caching for `/chat`, install the pinned backend requirements in the existing virtual
environment. Set `CONDUIT_REDIS_PORT=6380` and `CONDUIT_CACHE_REVISION` to a label for the
verified local data and Gemini deployment in `backend/.env`. Start Redis and then start or restart
FastAPI with those settings.

```bash
docker compose --env-file backend/.env -f backend/compose.yaml --profile cache up -d redis
```

The cache lives in memory on loopback. A validated answer expires 10 minutes after insertion.
Empty SQL answers and cited answers with an evidence gap are eligible. Truncated SQL, clarification,
insufficient evidence, rejection, and failure run without storing an answer.

Conduit checks for a match after resolving the turn. The key includes the exact question, effective
account, document, date and follow-up inputs, and the deployment's data, model and backend code
identities. RAG also requires a compatible published index with the expected passage count.
Disable caching during data, index, or model maintenance. Verify the new deployment, use a new
revision label, and restart FastAPI before re-enabling it. An upstream model update that the
operator cannot observe may leave an old answer reusable until its expiration.

Unset `CONDUIT_REDIS_PORT` for uncached HTTP evaluation. Python evaluations calling the streaming
entry directly can pass `bypass_cache=True`. The panel shows a bypass when a dependency cannot
be established. If Redis is unavailable or an entry is malformed, the chat runs the workflow once
and reports that the cache was unavailable.

### Account and Source Lookups

- `GET /accounts` lists account IDs and names. An optional `q` of up to 64 characters matches
  a literal name substring regardless of case or an exact account ID.
- `GET /accounts/{account_id}/documents` lists IDs, titles, document types, and source dates
  through the requested `reference_date`. A known account can have an empty list. An unknown
  account returns 404 with `account_not_found`.
- `GET /accounts/{account_id}/sources/{citation_id}` returns the original passage with its
  title, date, account ID, document ID, passage number, and citation ID. For a link from an
  answer, use the source's account and citation IDs and the answer's reference date. For example,
  `/accounts/A000001/sources/D000001-N:p2?reference_date=2026-10-20` opens one account-note passage.
  A missing passage, ownership mismatch, or source after the cutoff returns 404 with
  `passage_not_found`.

Both lists sort by ID and return `items` and `next_offset`. Pass the returned offset to request
the next page. A null offset marks the last page. `limit` defaults to 50 and accepts 1–100.
`offset` defaults to 0 and accepts 0–10,000. Document and passage lookups use the same date
format and default as the workflows.

Lookups read PostgreSQL directly and stay available while inference is busy. Invalid lookup
inputs return 422 with `invalid_request`. Database failures return 500 with `database_failed`.

## Hosted Generation

SQL, summary, and RAG use Gemini 4 Hydrogen through LangChain's ChatGoogleGenerativeAI
with low thinking. Each generation attempt sends one HTTP request. SQL can make a second
Hydrogen call to repair an eligible database error. Pydantic and the workflow validate
complete answers, including citations and SQL, before returning them.

A generation quota error ends the request and returns HTTP 429 with
`generation_rate_limited` or `generation_daily_quota_exhausted`. When Gemini supplies
reliable retry timing, the response includes `Retry-After`.

Set `GEMINI_API_KEY` in the private server environment. Use the free plan
with billing disabled and send only synthetic project data. The shared 16 KiB UTF-8 prompt
limit applies to SQL, summary, and RAG. Summary still rejects source documents over 4,000
characters. Summary and RAG allow up to 1,536 output tokens per attempt.

## Index the Existing Passages

The current Conduit database serves the verified Gemini index. The following procedure applies
when building an index for another database.

The indexer compares the loaded source rows with the versioned corpus. It calls the Gemini
Developer API with Gemini Embedding 2 to create one 1,536-dimensional vector per passage.
A passage input includes its title and text. PostgreSQL saves each validated vector by passage
key in a private staging table. After all 2,400 keys are staged, publish the complete index.

## Retrieve Scoped Passages

[`retrieve_evidence()`](../backend/src/conduit/retrieval.py) takes a question, an account ID or a
document ID, and a reference date. A document can identify its owner. Missing or conflicting account
selections need clarification. An unavailable document or empty scope ends before embedding.

For a valid scope, the Google GenAI SDK embeds the full question once with the same model used for the
index. PostgreSQL filters by account, optional document, and source date before sorting by cosine
distance. It returns up to 12 original passages with their citation IDs and dates. Missing or
incompatible vectors cause a retrieval failure. An embedding quota error ends the request before generation. The cited RAG branch
uses the model to assess which passages support an answer.

## LangSmith Tracing

LangGraph creates graph/node spans, and LangChain creates the model span automatically. The graph root uses the local `request_id`. Each model span uses its `attempt_id` beneath the node that calls the model.

To debug a request, find its root, inspect the selected evidence and exact model prompt, then follow the model response into validation and the final outcome. A successful model span can still produce an invalid summary. Use provider-reported token usage and count each model attempt once. Missing usage means unknown, never zero.

Tracing requires `LANGSMITH_TRACING=true` and a private `LANGSMITH_API_KEY`. The SDK supplies the
standard endpoint. To trace to a LangSmith agent, set both `LANGSMITH_AGENT_ID` and
`LANGSMITH_AGENT_ENVIRONMENT` to the actual destination.

## Local Run Records

[RunRecord](../backend/src/conduit/run_record.py) saves one JSON file per request under ignored `data/runs/`, so debugging works without LangSmith. Each record keeps accepted inputs, final results, attempt IDs, exact prompts/settings, returned usage and safe error types, excluding credentials.

`request_seconds` measures validation through the final result, excluding rendering, saving and final trace flushing. `model_seconds` brackets the invocation.

Early outcomes have zero attempts. Operational record success can include a correct clarification, so inspect `result.outcome` for the domain result. A save failure preserves the computed answer and returns an explicit record error.

The run record shows each SQL executor outcome, with the elapsed time, safe failure reason, and
PostgreSQL error code when available. If a repair succeeds, the record still shows the first error.

The RAG run record adds retrieval elapsed time, candidate count, and outcome. Retrieval timing
includes query embedding, which has its own attempt count, time and usage when available. Generation usage is recorded per attempt.
