# Domain and Data

Approved on 2026-10-20. Source of truth for the schema and business definitions.

## Scope

Customer-success data for a fictional business software company: at least 3,000 synthetic accounts,
each with zero or more contracts, tickets, and dated documents. Contracts represent subscriptions.
Billing, payments, contacts, products, and status histories are excluded.

## Schema

Tables use PostgreSQL's `public` schema. Fields are required unless marked optional (null).
IDs are stable text, independent of names or insertion order. Names may repeat.
Primary keys are each table's own ID, except passages: `(document_id, passage_number)`.

| Table | Fields | Rules |
| --- | --- | --- |
| `accounts` | `account_id`, `name`, optional `industry` | Name and supplied industry must be nonblank. |
| `contracts` | `contract_id`, `account_id`, `annual_value_usd`, `start_date`, `end_date`, optional `renewal_date` | Values cannot be negative, starts must precede ends, and known renewal dates must match end dates. |
| `support_tickets` | `ticket_id`, `account_id`, `subject`, `opened_on`, optional `closed_on` | Subjects must contain text, and closing dates cannot precede opening dates. |
| `documents` | `document_id`, `account_id`, `title`, `document_type`, `source_date` | Titles must contain text. The type must be `account_note`, `meeting_summary`, or `support_document`. |
| `document_passages` | `document_id`, `passage_number`, `text` | Paragraph numbers must be positive integers, and text cannot be blank. |

Fields use text except calendar dates, exact USD amounts (`numeric(12,2)`), and integer passage numbers.
The database enforces constraints and parent links, provides lookup indexes, and never deletes related
records automatically.

Contracts, tickets, and documents belong to accounts through `account_id`.
Passages belong to documents through `document_id`. Support documents have no direct ticket link.

The loader requires one or more paragraphs per document, numbered from 1 without gaps.
Join them in order with blank lines to restore the body. Do not store a duplicate.
Citations such as `D000001:p2` identify original paragraphs with their document title, account, and date.
Retrieval chunks retain these references. Owners, actions, and concerns remain in source text.

## Business rules

- **Dates:** snapshot: 2026-10-20, `America/New_York`. Each request has an explicit reference date,
  frozen for evaluations. Changing it cannot reveal unrecorded events. Generated contract starts,
  ticket openings/closings, and source dates cannot exceed the snapshot, although planned ends and renewals may be later.
- **Active customer:** has a contract where `start_date <= reference_date < end_date`.
- **Annual contract value (ACV):** a contract's annual recurring USD value, excluding taxes and one-time fees.
  Values are already annualized for all contract lengths, so do not multiply by 12, prorate, or treat them as earned revenue.
  Account ACV sums active contracts, or zero if none.
- **Renewal:** an opportunity, not a commitment. A missing renewal stays unknown even when the
  end date is known. Current-customer renewal questions use active contracts unless asked otherwise.
- **Next quarter:** the next calendar quarter. From the snapshot:
  `2027-01-01 <= renewal_date < 2027-04-01`. Unknown dates do not qualify.
- **Open ticket:** opened by the reference date, with no closing date or one after that date.
  Status is derived from dates.
- **Money and nulls:** transfer money as decimal strings, never floating-point numbers. Zero is
  a known amount. Null means unknown, never zero or an empty string. Group missing industry as
  unknown and include rows with missing optional fields in counts.
- **Result rows:** return one row per account, contract, or ticket according to the question,
  unless an aggregate is requested. Include IDs and explain the row meaning. Count customers by
  distinct account IDs. Aggregate related tables separately or test for matching records to prevent
  joins from inflating totals.
- **Thresholds:** distinguish individual contract value from account ACV. Contract-value and renewal
  filters must match the same contract.
  Clarify ambiguous wording and state the interpretation.
- **Evidence:** use database rows for exact values, dates, and counts, and use passages for cited narratives.
  Preserve missing details and conflicts without overwriting database facts. Before ranking, restrict
  sources to the selected account, any document selection, and dates through the reference date.
  Clarify similar names. Accounts without documents have no narrative evidence. Label data synthetic.

## Local storage

Docker Compose runs PostgreSQL 16/pgvector 0.8.7 on demand at `127.0.0.1:5433` only.
WSL Python connects through Psycopg. Volume `conduit_pgdata` survives stops. Credentials stay
in ignored `backend/.env`. Use the administrator only for bootstrap/tests, and Task 2.4's restricted
role for generated SQL.
