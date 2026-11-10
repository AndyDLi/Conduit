# Inference Workflow

Conduit has separate LangGraph entry points for selected-document summaries, standalone SQL, and
cited RAG. LangChain calls the local model, and LangSmith exposes the graph, node, and model spans for inspection.

## LangGraph Workflows

### Selected-Document Summary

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

`run_sql()` takes a question, an optional account ID, and a reference date that defaults to the
data snapshot. The model uses the approved tables and business rules to propose one query or ask
for clarification. Conduit validates the query before connecting as the restricted PostgreSQL
reader. An empty result still counts as an answer and keeps its column metadata.
[SQL workflow](../backend/src/conduit/sql_workflow.py)

An undefined column or grouping error allows one repair. The model gets the original context, failed
SQL, and a fixed hint. The revised query goes through the same checks. If the model states both
contract and account value as possible bases for a threshold, Conduit can turn that clarification
into a direct question. The run record keeps the raw reply.

The initial prompt can use up to 4,608 bytes and the repair prompt up to 4,096 bytes. Each model call
uses a 4,096-token context, a 512-token output limit, and a 240-second read timeout.

### Standalone Cited RAG

[`run_rag()`](../backend/src/conduit/rag_workflow.py) takes a question, an account ID or document
ID, and a reference date that defaults to the data snapshot. A selected document can identify its
account. The graph uses the same scope checks as standalone retrieval.

1. **Retrieve.** Rank up to 12 eligible passages. Clarification, missing evidence, invalid input, or
   retrieval failure ends the request before generation. Build a prompt from the full set of ranked
   passages, their citation IDs, and their dates. A prompt over 3,072 UTF-8 bytes returns
   `prompt_too_long`.
2. **Generate.** Use one LangChain call to the local Ollama model. Ask for short cited claims and any
   gaps in the evidence. The prompt marks passage text as untrusted and asks the model to
   distinguish dated changes from unresolved conflicts. The call uses a 4,096-token context,
   a 768-token output ceiling, and a 240-second read timeout.
3. **Validate.** Parse the structured response and check each citation against the supplied
   passages. An empty claim list returns `insufficient_evidence`. A valid answer includes the
   claims, any missing evidence, and the original cited excerpts with titles and source dates.
   Invalid output returns a failure. Human review compares each claim with its excerpts to check
   factual support and coverage.

## Local HTTP Service

- `GET /health` checks that the API is running without contacting PostgreSQL or Ollama.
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
rejections (422) and failures (500). The API runs one workflow at a time and returns 503 with
`inference_busy` when another is running. Use `request_id` to find the record under `data/runs/`.
If the save fails, `record_error` reports it alongside the outcome.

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

## LangChain Call

[model.py](../backend/src/conduit/model.py) creates `ChatOllama` for the local `qwen3.5:4b-q4_K_M` model with thinking disabled. `call_model()` invokes it once and returns an `AIMessage` containing text, usage and runtime metadata. It rejects blank or incomplete responses and unexpected tool calls.

[summary.py](../backend/src/conduit/summary.py) owns the prompt and Pydantic response types. The prompt combines the question, selection/date and complete passages with citation guidance and three invented examples. Passage instructions are untrusted evidence. `create_summary_model()` passes the Pydantic JSON schema through Ollama's `format` setting.

Every summary item requires citations. Actions require owner, due date and completion fields, using null for unstated details. Completion accepts only true, false or null. Valid JSON and existing citation IDs do not establish factual support or coverage.

The summary uses a 4,096-token context, a 768-token output ceiling and a 240-second HTTP read timeout. It rejects sources over 4,000 characters or complete prompts over 4,608 UTF-8 bytes without trimming.

## Index the Existing Passages

The indexer checks that the loaded passages match the versioned corpus. It uses LangChain's
`OllamaEmbeddings` with the local `all-minilm:l6-v2` model to create one 384-dimensional vector
per original passage. PostgreSQL saves the full set in one transaction.

A rerun with a matching index returns `unchanged` without calling the embedding model. The
indexer rejects partial or incompatible indexes. A failed batch leaves the database untouched.

## Retrieve Scoped Passages

[`retrieve_evidence()`](../backend/src/conduit/retrieval.py) takes a question, an account ID or a
document ID, and a reference date. A document can identify its owner. Missing or conflicting account
selections need clarification. An unavailable document or empty scope ends before embedding.

For a valid scope, the Ollama client embeds the full question with the same model used for the
index. PostgreSQL filters by account, optional document, and source date before sorting by cosine
distance. It returns up to 12 original passages with their citation IDs and dates. Missing or
incompatible vectors cause a retrieval failure. Distance orders candidates. The cited RAG branch
uses the model to assess which passages support an answer.

## LangSmith Tracing

LangGraph creates graph/node spans, and LangChain creates the model span automatically. The graph root uses the local `request_id`. Each model span uses its `attempt_id` beneath the node that calls the model.

To debug a request, find its root, inspect the selected evidence and exact model prompt, then follow the model response into validation and the final outcome. A successful model span can still produce an invalid summary. Compare `usage_metadata` with Ollama's response counts and count tokens once, without adding parent-span totals. Missing usage means unknown, never zero.

Tracing requires explicit `LANGSMITH_TRACING=true`, a private key and the configured destination shown in [the environment example](../backend/.env.example). Missing credentials or unavailable/quota-limited delivery allow local execution without repeating inference.

## Local Run Records

[RunRecord](../backend/src/conduit/run_record.py) saves one JSON file per request under ignored `data/runs/`, so debugging works without LangSmith. Each record keeps accepted inputs, final results, attempt IDs, exact prompts/settings, returned usage and safe error types, excluding credentials.

`request_seconds` measures validation through the final result, excluding rendering, saving and final trace flushing. `model_seconds` brackets the invocation. Ollama durations remain separate nanosecond values.

Early outcomes have zero attempts. Operational record success can include a correct clarification, so inspect `result.outcome` for the domain result. A save failure preserves the computed answer and returns an explicit record error.

The run record shows each SQL executor outcome, with the elapsed time, safe failure reason, and
PostgreSQL error code when available. If a repair succeeds, the record still shows the first error.

The RAG run record adds retrieval elapsed time, candidate count, and outcome. Retrieval timing
includes the query embedding. The generation attempt reports tokens for the answer call.
