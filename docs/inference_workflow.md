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

An undefined column or grouping error allows one repair if a generation attempt remains. The model gets the original context, failed
SQL, and a fixed hint. The revised query goes through the same checks. If the model states both
contract and account value as possible bases for a threshold, Conduit can turn that clarification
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

- `GET /health` checks that the API is running without contacting PostgreSQL or either provider.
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
The API runs one workflow at a time and returns 503 with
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

## Hosted generation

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

Run the existing model smoke with `python -m conduit.model`. Start the HTTP service with
`python -m uvicorn conduit.api:app --host 127.0.0.1 --port 8000` after the matching index is
ready. Use the existing local PostgreSQL settings and `backend/src` on `PYTHONPATH`.

## Index the existing passages

The indexer compares the loaded source rows with the versioned corpus. It calls the Gemini
Developer API with Gemini Embedding 2 to create one 1,536-dimensional vector per passage.
A passage input includes its title and text. PostgreSQL saves each validated vector by passage
key in a private staging table. The indexer resumes matching staged keys across quota windows.

Use `python -m conduit.embeddings --limit N` with the remaining approved quota to build or
resume. After all 2,400 keys are staged, pause RAG traffic and run
`python -m conduit.embeddings --publish` to validate and swap the complete index in one
transaction. An existing legacy index is preserved in the private schema for rollback.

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

Tracing requires explicit `LANGSMITH_TRACING=true`, a private key and the configured destination shown in [the environment example](../backend/.env.example). Missing credentials or unavailable/quota-limited delivery allow local execution without repeating inference.

## Local Run Records

[RunRecord](../backend/src/conduit/run_record.py) saves one JSON file per request under ignored `data/runs/`, so debugging works without LangSmith. Each record keeps accepted inputs, final results, attempt IDs, exact prompts/settings, returned usage and safe error types, excluding credentials.

`request_seconds` measures validation through the final result, excluding rendering, saving and final trace flushing. `model_seconds` brackets the invocation.

Early outcomes have zero attempts. Operational record success can include a correct clarification, so inspect `result.outcome` for the domain result. A save failure preserves the computed answer and returns an explicit record error.

The run record shows each SQL executor outcome, with the elapsed time, safe failure reason, and
PostgreSQL error code when available. If a repair succeeds, the record still shows the first error.

The RAG run record adds retrieval elapsed time, candidate count, and outcome. Retrieval timing
includes query embedding, which has its own attempt count, time and usage when available. Generation usage is recorded per attempt.
