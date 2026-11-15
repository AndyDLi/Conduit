# Customer Data and Evaluation

Conduit models fictional customer relationships using real company names. Industries, contracts,
tickets, and narratives are synthetic. Relational records answer exact SQL questions, while dated
sources support summaries and cited answers. Data and reference checks are implemented.
Development evaluations cover selected-document summaries and standalone SQL. The reviewed SQL
baseline passed all eight answer cases and the value-basis clarification control. The
[evaluation contract](../eval/cases/contract.txt) records the SQL acceptance thresholds.
Scoped passage retrieval is available. Cited answer generation and automated scoring remain future work.

## Schema

The five source tables live in PostgreSQL's `public` schema. Fields are required unless listed as nullable.

| Table | Columns | Nullable Fields | Key and Parent Link |
| --- | --- | --- | --- |
| `accounts` | `account_id`, `name`, `industry` | `industry` | Primary key: `account_id`. |
| `contracts` | `contract_id`, `account_id`, `annual_value_usd`, `start_date`, `end_date`, `renewal_date` | `renewal_date` | Primary key: `contract_id`. Belongs to an account. |
| `support_tickets` | `ticket_id`, `account_id`, `subject`, `opened_on`, `closed_on` | `closed_on` | Primary key: `ticket_id`. Belongs to an account. |
| `documents` | `document_id`, `account_id`, `title`, `document_type`, `source_date` | None | Primary key: `document_id`. Belongs to an account. |
| `document_passages` | `document_id`, `passage_number`, `text` | None | Primary key: `(document_id, passage_number)`. Belongs to a document. |

Columns use text except calendar dates, `annual_value_usd` (`numeric(12,2)`), and `passage_number`
(integer). IDs remain stable across names and insertion order. Names are display labels, not identifiers.
The database enforces parent links and constraints, provides lookup indexes, and never deletes related
records automatically. [schema.sql](../backend/sql/schema.sql) defines the source tables.

[`passage_embeddings`](../backend/sql/passage_embeddings.sql) stores one derived pgvector value
per source passage. Its key `(document_id, passage_number)` references `document_passages`. Join
that row to `documents` for account and source date. The same key produces citations such as
`D000001-S:p1`. The Gemini Embedding 2 index stores 1536-dimensional vectors with the model tag,
input format, corpus version, and source snapshot identity. The generated SQL reader can access only accounts, contracts, and support tickets.

## Definitions

### Entities

| Term | Meaning |
| --- | --- |
| Account | A synthetic customer record with a real company name. One account may have multiple contracts, tickets, and documents, or none. |
| Contract | A subscription agreement for one account, with a date range and annual value. |
| Support ticket | A record of a customer issue, its subject, and opening/closing dates. |
| Document | Dated narrative evidence: an account note, meeting summary, or support document. |
| Passage | An original numbered document paragraph, used for citations and baseline retrieval. |

### Fields and Derived Terms

| Field or Term | Meaning |
| --- | --- |
| `account_id`, `contract_id`, `ticket_id`, `document_id` | Stable identities. Use IDs to resolve records and joins, rather than display names. |
| `name`, `industry` | Account display name and optional industry category. |
| `annual_value_usd` / contract ACV | Annual recurring USD value, excluding taxes and one-time fees. Already annualized for every contract length. |
| `start_date` | First day the contract can count as active. |
| `end_date` | First day the contract no longer counts as active. |
| `renewal_date` | Optional renewal opportunity date. |
| `subject` | Short description of the support issue. |
| `opened_on`, `closed_on` | Ticket opening date and optional closing date. |
| `title`, `document_type` | Document label and kind: `account_note`, `meeting_summary`, or `support_document`. |
| `source_date` | Date of the narrative source, used to determine historical evidence eligibility. |
| `passage_number`, `text` | Original paragraph position, starting at one, and its source text. |
| Reference date | The request's “as of” date for status, relative dates, and source eligibility. |
| Account ACV | Total annual value of the account's active contracts on the reference date. |
| Active customer / open ticket | Status derived from dates using the rules below, rather than a stored status field. |

## Business Rules

- **Dates:** the default reference date is 2026-10-20, `America/New_York`.
  Evaluation cases specify a fixed reference date for each request.
- **Active Customer:** at least one contract satisfies `start_date <= reference_date < end_date`.
  Account ACV sums active contracts, or zero if none qualify.
- **Renewals:** known dates equal contract end dates. Null stays unknown even when the end date exists.
  Current-customer renewal questions use active contracts unless stated otherwise.
- **Next Quarter:** include the next calendar quarter's first day and exclude the following quarter's
  first day. At the snapshot: `2027-01-01 <= renewal_date < 2027-04-01`. Unknown dates do not qualify.
- **Open Ticket:** opened by the reference date, with `closed_on` null or later than that date.
  Closure on the reference date means closed.
- **Values:** use exact decimal strings for money and ISO dates. Null means unknown, distinct from zero
  or empty text. Group missing industry as unknown and include rows with missing optional fields in counts.
- **Rows and Thresholds:** return one row per requested account, contract, or ticket, or the requested aggregate.
  Include IDs and row meaning. Count distinct accounts and aggregate related tables separately or
  check for matching rows to avoid inflated totals. Contract-value and renewal filters must match the
  same contract. Clarify contract value versus account ACV and state the interpretation.
- **Validity:** names, titles, subjects, passage text, and supplied industry must be nonblank.
  Require nonnegative contract values, start before end, closing on/after opening, and positive passage numbers.

Two active $40,000 contracts give an account ACV of $80,000. Neither contract exceeds $50,000.

## Dataset Scope and Evidence

- **Fixed Synthetic Data, Seed 42:** 3,000 accounts, 5,373 contracts, and 4,411 tickets.
- **Company Names:** the fixed [catalog](../data/company_names.json) contains 35 familiar companies
  and 2,965 additional real names.
- **Narratives:** 600 documents and 2,400 passages across 200 accounts: three documents per covered
  account and four paragraphs per document. The other 2,800 accounts have no documents.
- **Coverage:** similar names, dated updates, conflicts, repeated statements, missing owners and
  deadlines, and untrusted instructions. Billing, payments, contacts, products, and status histories
  remain outside scope.
- **Dates:** generated starts, ticket openings and closings, and source dates cannot exceed the snapshot.
  Planned ends and renewals may fall later.

Citations such as `D000001-N:p2` identify original paragraphs with document title, account, and date.
The loader requires at least one passage per document, numbered consecutively from one, and rebuilds
the body with blank-line separators instead of storing a duplicate. It rejects bodies over 4,000
characters, including separators, without truncating evidence. All data is synthetic.

## Workflow Rules

The prepared references and cases capture these expectations. Summary, SQL, and scoped retrieval
take standalone requests. Retained context belongs to a later phase.

### Evidence and Scope

SQL references provide exact values, dates, and counts, while passages support narrative claims.
Evidence must match the resolved account, any selected document, and the reference date before ranking.
Cases cover ambiguous names, missing evidence, dated updates, and unresolved conflicts.
Source instructions remain untrusted, and answers must preserve missing details without inventing
facts or citations or replacing database facts with narrative claims.

### Bounded Follow-Ups

Context contains account and document IDs, the reference date, and one previous question.
Current and previous questions each allow 1–2,000 characters.
The last successful SQL result contributes its kind (accounts, contracts, or tickets), at most 20
distinct row IDs, and whether the list is complete.
Context excludes older history and arbitrary assistant prose.

Current selections take priority, a document can identify its account, and conflicting or ambiguous
selections require clarification.
Account changes clear the old document and SQL scope, date changes invalidate SQL scope, and reset
clears all retained context.
Aggregates without IDs cannot resolve “those”, while incomplete lists require clarification or a new
full query for “all of those”.
Requests limited to shown rows may use retained IDs when that limit is stated.

### Routing and Controlled Failures

Cases assign exact relational questions to SQL, selected-document summaries to summarization, and
account narratives to RAG.
Ambiguous requests require clarification without querying a guessed scope, combined SQL-to-RAG
briefings require narrowing, and prohibited SQL must be rejected without execution or bypass repairs.
The repair-exhaustion case specifies one eligible repair after the original query, then failure
after two SQL-generation attempts with no third attempt or completed answer.
Its injected read errors stay outside model inputs and represent controlled behavior, rather than
natural model failure rates.

## Evaluation and Follow-Up Contract

Case inputs and answer labels live in separate files, and the input loader returns only case IDs and
request inputs. The case checker validates their mappings and SQL references.
[contract.txt](../eval/cases/contract.txt) records detailed follow-up and evaluation rules.

### Cases and Separation

| Split | SQL | Summary | RAG | Control | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 8 | 3 | 4 | 9 | 24 |
| Held-out | 8 | 4 | 4 | 8 | 24 |

Development has 15 reviewed references supporting prompt tuning, model selection, and threshold setting.
Held-out has 16 reviewed answer keys reserved for the final comparison after tuning.
