# Inference Workflow

Conduit serves selected-document summaries and standalone SQL through separate LangGraph entry points.
FastAPI calls the same functions available to local callers. LangChain calls the local model, and
LangSmith exposes the graph, node, and model spans for inspection.

## LangGraph Workflows

### Selected-document summary

`SummaryState` carries the question, document/account selection, reference date, loaded evidence, prompt, response text and final result. Every request gets fresh state and a local request record.

```mermaid
flowchart LR
    L[load_document] --> G[generate_summary] --> V[validate_summary] --> E[END]
    L -->|selection, evidence or length outcome| E
```

1. **Load Evidence.** Resolve the document within its account and reference date. Missing selection or conflicting account/document IDs need clarification. Build the bounded prompt here. Missing evidence or excessive input ends the graph before inference.
2. **Generate.** Make one LangChain call with the prepared prompt and structured JSON response schema.
3. **Validate.** Parse the JSON, check required fields/types/dates and reject citations outside the selected passages. Return facts, concerns, actions and cited source text.

Final outcomes are answer, clarification, insufficient_evidence, rejected or failure. The graph has no retry loop, message history or checkpoint store.

### Standalone SQL

`run_sql()` takes a question, an optional resolved account ID, and a reference date. The default date is the
fixed data snapshot. The SQL graph carries this context through the initial candidate and any repair.
[SQL workflow](../backend/src/conduit/sql_workflow.py)

1. Build a bounded prompt with the approved tables, business rules, and request context. The model
   returns one SQL candidate with its row meaning or asks for clarification.
2. Validate the candidate against the read policy before connecting. Execute accepted SQL through the
   restricted PostgreSQL reader. An answer includes the executed SQL, row meaning, typed rows, ordered
   column metadata, and a truncation flag. An empty result keeps its columns and counts as an answer.
3. Allow one repair after an undefined column or grouping error from PostgreSQL. Give the model the same
   request context, the failed SQL, and a fixed error hint. The repair must fit the prompt cap and pass the
   same validator and executor. The graph ends after repaired execution.

Clarification, rejection, and failure are separate outcomes. When the model returns a statement
about a threshold that explicitly compares individual contract value with total account value,
Conduit asks which value basis to use. The run record keeps the model's raw reply.

SQL uses a 4,608-byte initial prompt cap, a 4,096-byte repair cap, a 4,096-token context, a 512-token
output ceiling, and a 240-second model read timeout per attempt.

## Local HTTP Service

With the existing database and Ollama services running, load the private environment and start
Uvicorn from the repository root in WSL.

```bash
set -a
source backend/.env
set +a
PYTHONPATH=backend/src .venv/bin/python -m uvicorn conduit.api:app --host 127.0.0.1 --workers 1
```

`GET /health` reports process liveness without contacting PostgreSQL or Ollama. `POST /sql`
accepts a JSON `question`, optional `account_id`, and optional `reference_date`. `POST /summary`
also accepts optional `document_id`. Omit it to request a document-selection clarification.
The question must be nonblank and at most 2,000 characters. Selection IDs are strings of up to
64 characters or null. The date uses `YYYY-MM-DD` and defaults to the 2026-10-20 snapshot in
America/New_York.

The POST responses use `outcome`. Answers, clarifications, and insufficient evidence return 200.
Rejections return 422, and workflow failures return 500. The single local worker handles one
workflow at a time. Overlapping POSTs return 503 with `reason` set to `inference_busy`. When a
workflow completes, use `request_id` to find its file under `data/runs/`. `record_error` reports
any save failure alongside the workflow outcome.

SQL answers include the executed query, row meaning, account selection, reference date, and
ordered column names with PostgreSQL type IDs. Rows are arrays in column order. Decimals use
exact strings, dates use ISO strings, and missing values use JSON null. `interpreted_filters`
shows clause-tagged conditions from the executed query, including conditions local to a join or
subquery. A null expression means the SQL renderer could not reproduce that condition faithfully.
The explanation describes the rows returned and indicates when the executor truncated the result.
Summary answers include structured facts, concerns, and actions with their cited source passages.

## LangChain Call

[model.py](../backend/src/conduit/model.py) creates `ChatOllama` for the local `qwen3.5:4b-q4_K_M` model with thinking disabled. `call_model()` invokes it once and returns an `AIMessage` containing text, usage and runtime metadata. It rejects blank or incomplete responses and unexpected tool calls.

[summary.py](../backend/src/conduit/summary.py) owns the prompt and Pydantic response types. The prompt combines the question, selection/date and complete passages with citation guidance and three invented examples. Passage instructions are untrusted evidence. `create_summary_model()` passes the Pydantic JSON schema through Ollama's `format` setting.

Every summary item requires citations. Actions require owner, due date and completion fields, using null for unstated details. Completion accepts only true, false or null. Valid JSON and existing citation IDs do not establish factual support or coverage.

The summary uses a 4,096-token context, a 768-token output ceiling and a 240-second HTTP read timeout. It rejects sources over 4,000 characters or complete prompts over 4,608 UTF-8 bytes without trimming.

## LangSmith Tracing

LangGraph creates graph/node spans, and LangChain creates the model span automatically. The graph root uses the local `request_id`. Each model span uses its `attempt_id` beneath `generate_summary`, `generate_sql`, or `repair_sql`.

To debug a request, find its root, inspect the selected evidence and exact model prompt, then follow the model response into validation and the final outcome. A successful model span can still produce an invalid summary. Compare `usage_metadata` with Ollama's response counts and count tokens once, without adding parent-span totals. Missing usage means unknown, never zero.

Tracing requires explicit `LANGSMITH_TRACING=true`, a private key and the configured destination shown in [the environment example](../backend/.env.example). Missing credentials or unavailable/quota-limited delivery allow local execution without repeating inference.

## Local Run Records

[RunRecord](../backend/src/conduit/run_record.py) saves one JSON file per request under ignored `data/runs/`, so debugging works without LangSmith. Each record keeps accepted inputs, final results, attempt IDs, exact prompts/settings, returned usage and safe error types, excluding credentials.

`request_seconds` measures validation through the final result, excluding rendering, saving and final trace flushing. `model_seconds` brackets the invocation. Ollama durations remain separate nanosecond values.

Early outcomes have zero attempts. Operational record success can include a correct clarification, so inspect `result.outcome` for the domain result. A save failure preserves the computed answer and returns an explicit record error.

Each SQL attempt that reaches the executor records its outcome and any safe reason, PostgreSQL error code,
and elapsed time. A successful repair keeps the first execution error in the same request record. Saved
rows represent money as exact decimal strings and dates in ISO format. The Python result retains its
Psycopg values.
