# Domain and Data

Approved on 2026-10-20. This is the source of truth for the schema and business definitions.
It records the design; the database and dataset have not been built yet.

## What the data represents

Conduit serves a fictional customer-success team at a business software company.
It uses at least 3,000 synthetic customer accounts, their subscriptions, support issues,
and dated notes. An account can have several contracts, tickets, and documents, or none.
Billing, payments, contacts, products, and histories of status changes are outside this dataset.

## The five tables

Each row describes one item. Every field is required unless marked optional.
Record IDs are stable text values, such as `A000001` or `D000001`; they do not depend on
names or insertion order. Account names can repeat. Tables belong in PostgreSQL's `public` schema.
The first four tables use their own ID as the unique database identifier (primary key).
Passages use `(document_id, passage_number)` together as their primary key.

| Table | Fields | Rules |
| --- | --- | --- |
| `accounts` | `account_id`, `name`, optional `industry` | Name must contain text; industry must contain text when supplied. |
| `contracts` | `contract_id`, `account_id`, `annual_value_usd`, `start_date`, `end_date`, optional `renewal_date` | Belongs to one account. Value cannot be negative. Start must precede end. A known renewal date equals the end date. |
| `support_tickets` | `ticket_id`, `account_id`, `subject`, `opened_on`, optional `closed_on` | Belongs to one account. Subject must contain text. Closing cannot precede opening. |
| `documents` | `document_id`, `account_id`, `title`, `document_type`, `source_date` | Belongs to one account. Title must contain text. Type is `account_note`, `meeting_summary`, or `support_document`. |
| `document_passages` | `document_id`, `passage_number`, `text` | Belongs to one document. Paragraph numbers start at 1; each number occurs once per document. Text cannot be blank. |

Names, subjects, titles, document types, and passage text use text fields. All business dates
use calendar dates. Money uses `numeric(12,2)`: an exact USD amount with two decimal places.
Passage numbers are positive integers. Optional fields use null for missing information.
The database must enforce valid parent links and the rules above, with ordinary lookup indexes.
Deleting an account or document must not automatically delete its related records.

Contracts, tickets, and documents connect to `accounts` through `account_id`.
Passages connect to `documents` through `document_id`; their account comes from that document.
Support documents describe account-level issues and do not need a direct ticket link.

Every document has at least one paragraph, numbered without gaps. The loader checks this.
Joining its paragraphs in order with a blank line restores the document; do not store a second body.
A citation such as `D000001:p2` points to paragraph 2 and its document title, account, and date.
Later retrieval chunks must retain these original references. Owners, actions, and concerns stay
in the source text, including missing details and conflicting claims.

## Business rules

- **Reference date:** the initial snapshot is 2026-10-20 in `America/New_York`. Each request
  uses an explicit reference date; evaluations use the frozen date, not the computer clock.
  Other dates can filter these records but cannot reveal unrecorded events or future evidence.
- **Active customer:** has at least one contract that has started and has not ended on the
  reference date: `start_date <= reference_date < end_date`. End dates are excluded.
  Accounts with no contracts, or only expired or future contracts, are inactive.
- **Annual contract value (ACV):** one contract's recurring USD value for a year, excluding
  taxes and one-time fees. Account ACV sums its active contracts; no active contracts means zero.
  Values are already annualized, including multi-year terms. Do not multiply by 12, prorate
  by remaining days, treat the whole term's value as ACV, or present ACV as earned revenue.
- **Renewal:** a known renewal opportunity, not a promise that the customer will renew.
  A missing renewal date stays unknown even when the contract end is known. Renewal questions
  about current customers use active contracts unless the user asks otherwise.
- **Next quarter:** the next calendar quarter, not the next 90 days. From 2026-10-20, include
  renewal dates from 2027-01-01 through 2027-03-31; exclude 2027-04-01. Unknown dates do not qualify.
- **Open ticket:** opened by the reference date and either not closed or closed after that date.
  A ticket is closed on its closing date. No separate ticket or customer status field is needed.
  Generated opening, closing, contract-start, and source dates cannot assert events after the
  snapshot; planned contract ends and renewals can be later.
- **Money and missing values:** known amounts include zero; unknown contract values are outside
  this schema. Pass money between files and services as decimal strings, not floating-point numbers.
  Keep missing industry and dates as null, not empty strings or invented values. Group missing
  industry as unknown. Count rows even when an optional field is missing. Only an empty account
  ACV sum defaults to zero.
- **What a result row means:** customer questions return one row per account, contract questions
  one per contract, and ticket questions one per ticket, unless an aggregate is requested.
  Show the identifiers and explain the row meaning. Count customers by distinct account IDs.
  Aggregate each related table separately or check whether a matching record exists: joining two
  contracts to three tickets creates six rows and would otherwise inflate totals.
- **Value thresholds:** a contract threshold applies to one contract; an account ACV threshold
  applies to its active-contract total. For a contract above $50,000 renewing next quarter, both
  conditions must match the same active contract. Return the customer once. Two $30,000 contracts
  do not meet that per-contract threshold. Clarify ambiguous wording and state the rule applied.
- **Evidence:** use database rows for exact values, dates, and counts; use source passages for
  cited concerns and summaries. Keep conflicting accounts of events visible without overwriting
  database facts. Retrieve only the selected account's evidence, apply any document restriction
  before ranking, and exclude sources later than the reference date. Clarify similar account names.
  An account without documents has no narrative evidence. Always describe the data as synthetic.

## Why this structure

Contracts already hold subscription values and renewal dates, so a separate subscription table
would duplicate them. Original paragraphs give both summaries and retrieved answers stable citations.
These five tables support the three workflows without adding a billing system or duplicate status fields.
