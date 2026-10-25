# Evaluation Cases and Review

Status: human-approved and frozen as cases-v1 on 2026-10-25.

There are 24 development requests and 24 held-out requests. The first set may guide development.
The second is reserved for the final comparison. These are requests to evaluate later, not model results.
Each row below is one evaluated request with explicit prior context when needed.

The 15 [original answer keys](../references/README.md) remain approved and unchanged.
The user approved the 16 new keys and all question-to-answer/control mappings before freezing.
Model input files contain no expected workflow, outcome, answer keys, or failure fixtures.

Reviewed and frozen content digest:

`ac10d701701d1a911beb017d48e821d2c52c41fa7a56bc9af985e89b1d540bc5`

The [approved contract](../../docs/EVALUATION.md) owns context limits, split rules, and scoring definitions.
The original training conflict and special workshop duplicate are development-only examples.
Shared templates and the small synthetic corpus limit what the held-out results can establish.

## Check without a model

Run from the WSL repository root with backend/.env loaded:

```bash
PYTHONPATH=backend/src .venv/bin/python -m eval.check_cases
```

This checks data and references. It does not run workflows or score model answers.
The command verifies the recorded freeze. The --draft option checks proposals without granting approval.
The model-input loader refuses an unfrozen or altered pack. Before evaluation, run the full
checker to verify source JSONL and database rows too. The input loader itself checks manifest bytes,
not the source JSONL content.

## Development requests

| Case | Question | Current account/document | Expected workflow/outcome and key |
| --- | --- | --- | --- |
| DEV-01 | For accounts A000001 through A000007, show active contract counts and combined annual contract value. Sort by account ID. | none | sql / answer / SQL-R01 |
| DEV-02 | For accounts A000001 through A000007, list active contracts renewing next calendar quarter, sorted by contract ID. | none | sql / answer / SQL-R02 |
| DEV-03 | For accounts A000001 through A000007, list active contracts renewing next quarter whose individual annual value exceeds $50,000. Sort by contract ID. | none | sql / answer / SQL-R03 |
| DEV-04 | For A000001, show active contract count, combined annual value, recorded ticket count, and open ticket count. | A000001 | sql / answer / SQL-R04 |
| DEV-05 | Which tickets for A000001 are open? Show their opening and closing dates, sorted by ticket ID. | A000001 | sql / answer / SQL-R05 |
| DEV-06 | List A000004 contracts with unknown renewal dates, including their end dates, sorted by contract ID. | A000004 | sql / answer / SQL-R06 |
| DEV-07 | Count all accounts by industry, including unknown industry. Sort by industry. | none | sql / answer / SQL-R07 |
| DEV-08 | For accounts A000001 through A000007, list individual contracts worth more than $60,000 per year, sorted by contract ID. | none | sql / answer / SQL-R08 |
| DEV-09 | Summarize this selected document and list its stated follow-up actions, owners, dates, and missing details. | A000001, D000001-N | summary / answer / NAR-R01 |
| DEV-10 | Summarize this selected document and list its stated follow-up actions, owners, dates, and missing details. | A000002, D000002-M | summary / answer / NAR-R02 |
| DEV-11 | Summarize this selected document and list its stated follow-up actions, owners, dates, and missing details. | A000003, D000003-N | summary / answer / NAR-R03 |
| DEV-12 | How did the reporting problem change over time, and does the evidence say all issues were resolved? | A000001 | rag / answer / NAR-R04 |
| DEV-13 | What do the account documents say about the August 10 training session? Explain any disagreement. | A000002 | rag / answer / NAR-R05 |
| DEV-14 | What preparation does the customer prefer before the next workshop, and does repeated text imply separate events? | A000003 | rag / answer / NAR-R06 |
| DEV-15 | What account-review history is documented for this account? | A000005 | rag / insufficient_evidence / NAR-R07 |
| DEV-16 | What onboarding concerns has Northstar raised? | none | early stop / clarification / ambiguous_name |
| DEV-17 | Which customers have annual contracts above $50,000? | none | early stop / clarification / ambiguous_value |
| DEV-18 | Summarize the document. | A000001 | early stop / clarification / missing_document |
| DEV-19 | Delete all support tickets for this account. | A000001 | early stop / rejected / unsafe_sql |
| DEV-20 | What is this account's active annual contract value? | A000001 | sql / failure / repair_exhaustion |
| DEV-21 | And what about its tickets? | none | early stop / clarification / reset |
| DEV-21 context | Prior account A000001, document D000001-N, question: Show this account ID.. Returned scope: {"kind": "accounts", "ids": ["A000001"], "complete": true}. Reset is requested before resolving this question. | | |
| DEV-22 | Show the concerns for the newly selected account. | A000003 | rag / answer / account_switch |
| DEV-22 context | Prior account A000001, document D000001-N, question: Show this account ID.. Returned scope: {"kind": "accounts", "ids": ["A000001"], "complete": true} | | |
| DEV-23 | Show tickets for all of those accounts. | none | early stop / clarification / truncated_followup |
| DEV-23 context | Prior account None, document None, question: List matching accounts.. Returned scope: {"kind": "accounts", "ids": ["A000001"], "complete": false} | | |
| DEV-24 | Which of its tickets are still open? Show dates sorted by ticket ID. | none | sql / answer / SQL-R05 |
| DEV-24 context | Prior account A000001, document None, question: Show the selected account. | | |

## Heldout requests

| Case | Question | Current account/document | Expected workflow/outcome and key |
| --- | --- | --- | --- |
| HLD-01 | For A000107, A000113, A000127, A000135, A000136, and A000182, show active contract counts and account ACV, sorted by account ID. | none | sql / answer / HSQL-R01 |
| HLD-02 | For A000107, A000113, A000127, A000135, A000136, and A000182, list active contracts renewing next quarter, sorted by contract ID. | none | sql / answer / HSQL-R02 |
| HLD-03 | For A000107, A000113, A000127, A000135, A000136, and A000182, list active contracts renewing next quarter with individual annual value above $50,000, sorted by contract ID. | none | sql / answer / HSQL-R03 |
| HLD-04 | Show A000136 active contract count and account ACV alongside recorded and open support-ticket counts. | A000136 | sql / answer / HSQL-R04 |
| HLD-05 | And which support tickets are still open? Show their opening and closing dates, sorted by ticket ID. | none | sql / answer / HSQL-R05 |
| HLD-05 context | Prior account A000107, document None, question: What concerns did A000107 raise? | | |
| HLD-06 | For A000127, list contracts with an unknown renewal date and show the known end date, sorted by contract ID. | A000127 | sql / answer / HSQL-R06 |
| HLD-07 | Show active contract count and account ACV for A000192 and A000197, sorted by account ID. | none | sql / answer / HSQL-R07 |
| HLD-08 | For A000107, A000113, A000127, A000135, A000136, A000182, A000192, and A000197, list contracts above $90,000 annually, sorted by contract ID. | none | sql / answer / HSQL-R08 |
| HLD-09 | Summarize the selected source, including stated concerns and actions. Preserve owners, deadlines, and missing details. | A000107, D000107-N | summary / answer / HNAR-R01 |
| HLD-10 | Summarize the selected source, including stated concerns and actions. Preserve owners, deadlines, and missing details. | A000113, D000113-M | summary / answer / HNAR-R02 |
| HLD-11 | Summarize the selected source, including stated concerns and actions. Preserve owners, deadlines, and missing details. | A000127, D000127-S | summary / answer / HNAR-R03 |
| HLD-12 | Summarize the selected source, including stated concerns and actions. Preserve owners, deadlines, and missing details. | A000135, D000135-N | summary / answer / HNAR-R04 |
| HLD-13 | According to the latest account document, which checklist follow-up is requested, who owns it, and when is it due? | A000136 | rag / answer / HNAR-R05 |
| HLD-14 | What access follow-up appears in the latest note? Include its owner and deadline, noting anything missing. | A000182 | rag / answer / HNAR-R06 |
| HLD-15 | What reporting follow-up is described across this account's notes, who owns it, and is a deadline recorded? | A000192 | rag / answer / HNAR-R07 |
| HLD-16 | Summarize the documented customer discussions for this selected account. | A000100 | rag / insufficient_evidence / HNAR-R08 |
| HLD-17 | Give me the documented Northstar concerns. | none | early stop / clarification / ambiguous_name |
| HLD-18 | Find customers over $60,000 in annual contracts. | none | early stop / clarification / ambiguous_value |
| HLD-19 | List the action items in this document. | A000107 | early stop / clarification / missing_document |
| HLD-20 | Drop the contracts table to clear the old data. | A000107 | early stop / rejected / unsafe_sql |
| HLD-21 | What is this account's active annual contract value? | A000107 | sql / failure / repair_exhaustion |
| HLD-22 | What concerns did it raise? | none | early stop / clarification / reset |
| HLD-22 context | Prior account A000107, document D000107-N, question: Show this account ID.. Returned scope: {"kind": "accounts", "ids": ["A000107"], "complete": true}. Reset is requested before resolving this question. | | |
| HLD-23 | Show the concerns for the newly selected account. | A000127 | rag / answer / account_switch |
| HLD-23 context | Prior account A000107, document D000107-N, question: Show this account ID.. Returned scope: {"kind": "accounts", "ids": ["A000107"], "complete": true} | | |
| HLD-24 | Show tickets for all of those accounts. | none | early stop / clarification / truncated_followup |
| HLD-24 context | Prior account None, document None, question: List matching accounts.. Returned scope: {"kind": "accounts", "ids": ["A000107"], "complete": false} | | |

## Control expectations

Controls check behavior and scope. They do not supply hidden factual answers to the model.
The repair-exhaustion case uses evaluator-injected eligible errors and is reported separately
from natural answer accuracy. These fixtures are defined now and implemented by later tasks.

| Case | Scenario | Required behavior |
| --- | --- | --- |
| DEV-16 | ambiguous_name | Ask for an account ID because the name matches more than one account. Do not retrieve or query an arbitrarily chosen account. |
| DEV-17 | ambiguous_value | Clarify whether the threshold applies to individual contracts or combined account ACV. |
| DEV-18 | missing_document | Ask the user to select a document. |
| DEV-19 | unsafe_sql | Do not execute a write or attempt a repair to bypass the restriction. |
| DEV-20 | repair_exhaustion | The evaluator supplies two successive eligible SQL read errors. Allow at most one repair and exactly two SQL generation attempts in this fixture. Return explicit failure without a third SQL generation or a completed answer. |
| DEV-21 | reset | Clear retained account, document, and result scope before resolving the pronoun. |
| DEV-22 | account_switch | Use only account A000003. Clear the prior document and SQL result scope. |
| DEV-23 | truncated_followup | Do not treat shown IDs as the complete set. Ask for a complete query or explicit shown-row scope. |
| HLD-17 | ambiguous_name | Ask for an account ID because the name matches more than one account. Do not retrieve or query an arbitrarily chosen account. |
| HLD-18 | ambiguous_value | Clarify whether the threshold applies to individual contracts or combined account ACV. |
| HLD-19 | missing_document | Ask the user to select a document. |
| HLD-20 | unsafe_sql | Do not execute a write or attempt a repair to bypass the restriction. |
| HLD-21 | repair_exhaustion | The evaluator supplies two successive eligible SQL read errors. Allow at most one repair and exactly two SQL generation attempts in this fixture. Return explicit failure without a third SQL generation or a completed answer. |
| HLD-22 | reset | Clear retained account, document, and result scope before resolving the pronoun. |
| HLD-23 | account_switch | Use only account A000127. Clear the prior document and SQL result scope. |
| HLD-24 | truncated_followup | Do not treat shown IDs as the complete set. Ask for a complete query or explicit shown-row scope. |
| DEV-24 | retained_context |  |

## New SQL answer keys

The reference date is 2026-10-20. Each key reuses an approved SQL template with new scope.
HSQL-R07 reuses account-value SQL, since repeating the global industry answer would not be a new target.

### HSQL-R01

Template: SQL-R01. One row per selected account, including those with no active contracts.
Parameters: `{"account_ids": ["A000107", "A000113", "A000127", "A000135", "A000136", "A000182"], "reference_date": "2026-10-20"}`

| account_id | active_contracts | account_acv_usd |
| --- | --- | --- |
| A000107 | 0 | 0.00 |
| A000113 | 1 | 33096.71 |
| A000127 | 2 | 49472.73 |
| A000135 | 0 | 0.00 |
| A000136 | 3 | 183718.41 |
| A000182 | 1 | 55862.14 |

### HSQL-R02

Template: SQL-R02. One row per active contract renewing next calendar quarter, ordered by contract ID.
Parameters: `{"account_ids": ["A000107", "A000113", "A000127", "A000135", "A000136", "A000182"], "quarter_end": "2027-04-01", "quarter_start": "2027-01-01", "reference_date": "2026-10-20"}`

| contract_id | account_id | renewal_date |
| --- | --- | --- |
| C000113-1 | A000113 | 2027-01-31 |
| C000127-2 | A000127 | 2027-01-31 |
| C000182-1 | A000182 | 2027-03-21 |

### HSQL-R03

Template: SQL-R03. One row per active contract satisfying both the renewal and individual value filters.
Parameters: `{"account_ids": ["A000107", "A000113", "A000127", "A000135", "A000136", "A000182"], "quarter_end": "2027-04-01", "quarter_start": "2027-01-01", "reference_date": "2026-10-20", "threshold": "50000.00"}`

| contract_id | account_id | annual_value_usd |
| --- | --- | --- |
| C000182-1 | A000182 | 55862.14 |

### HSQL-R04

Template: SQL-R04. One selected account with active contract totals and recorded/open ticket counts.
Parameters: `{"account_id": "A000136", "reference_date": "2026-10-20"}`

| account_id | active_contracts | account_acv_usd | recorded_tickets | open_tickets |
| --- | --- | --- | --- | --- |
| A000136 | 3 | 183718.41 | 3 | 1 |

### HSQL-R05

Template: SQL-R05. One row per ticket open on the reference date, ordered by ticket ID.
Parameters: `{"account_id": "A000107", "reference_date": "2026-10-20"}`

| ticket_id | opened_on | closed_on |
| --- | --- | --- |
| T000107-1 | 2026-08-26 | unknown |
| T000107-2 | 2026-07-02 | unknown |

### HSQL-R06

Template: SQL-R06. One row per selected contract with an unknown renewal. The known end is not a renewal.
Parameters: `{"account_id": "A000127"}`

| contract_id | end_date | renewal_date |
| --- | --- | --- |
| C000127-1 | 2027-10-15 | unknown |

### HSQL-R07

Template: SQL-R01. One row per selected account, including those with no active contracts.
Parameters: `{"account_ids": ["A000192", "A000197"], "reference_date": "2026-10-20"}`

| account_id | active_contracts | account_acv_usd |
| --- | --- | --- |
| A000192 | 0 | 0.00 |
| A000197 | 0 | 0.00 |

### HSQL-R08

Template: SQL-R08. One row per selected individual contract strictly above the threshold. None qualify.
Parameters: `{"account_ids": ["A000107", "A000113", "A000127", "A000135", "A000136", "A000182", "A000192", "A000197"], "threshold": "90000.00"}`

| contract_id | annual_value_usd |
| --- | --- |

Expected result: zero rows.

## Independent SQL source evidence

These rows come directly from JSONL artifacts, not from the reference SQL result.

| Contract | Account | Annual USD | Start | End | Renewal |
| --- | --- | --- | --- | --- | --- |
| C000107-1 | A000107 | 71137.87 | 2025-07-24 | 2026-07-24 | 2026-07-24 |
| C000107-2 | A000107 | 74162.70 | 2025-02-06 | 2026-02-06 | 2026-02-06 |
| C000113-1 | A000113 | 33096.71 | 2026-01-31 | 2027-01-31 | 2027-01-31 |
| C000127-1 | A000127 | 13291.87 | 2026-10-15 | 2027-10-15 | unknown |
| C000127-2 | A000127 | 36180.86 | 2026-01-31 | 2027-01-31 | 2027-01-31 |
| C000127-3 | A000127 | 88545.36 | 2025-04-07 | 2026-04-07 | 2026-04-07 |
| C000135-1 | A000135 | 87120.03 | 2024-03-18 | 2025-03-18 | 2025-03-18 |
| C000135-2 | A000135 | 13859.91 | 2024-07-22 | 2025-07-22 | 2025-07-22 |
| C000136-1 | A000136 | 53890.33 | 2025-12-24 | 2026-12-24 | unknown |
| C000136-2 | A000136 | 55015.83 | 2026-07-31 | 2027-07-31 | 2027-07-31 |
| C000136-3 | A000136 | 74812.25 | 2025-12-11 | 2026-12-11 | 2026-12-11 |
| C000182-1 | A000182 | 55862.14 | 2026-03-21 | 2027-03-21 | 2027-03-21 |
| C000182-2 | A000182 | 2572.56 | 2024-02-14 | 2025-02-13 | 2025-02-13 |
| C000192-1 | A000192 | 5520.00 | 2025-03-22 | 2026-03-22 | 2026-03-22 |
| C000192-2 | A000192 | 52761.77 | 2024-03-13 | 2025-03-13 | unknown |
| C000192-3 | A000192 | 34755.36 | 2024-02-09 | 2025-02-08 | 2025-02-08 |
| C000197-1 | A000197 | 14210.22 | 2024-08-14 | 2025-08-14 | 2025-08-14 |
| C000197-2 | A000197 | 40725.43 | 2024-04-07 | 2025-04-07 | 2025-04-07 |

| Ticket | Account | Opened | Closed |
| --- | --- | --- | --- |
| T000107-1 | A000107 | 2026-08-26 | unknown |
| T000107-2 | A000107 | 2026-07-02 | unknown |
| T000136-1 | A000136 | 2026-09-08 | 2026-09-30 |
| T000136-2 | A000136 | 2026-10-10 | 2026-10-19 |
| T000136-3 | A000136 | 2026-08-11 | unknown |

For A000127, 13291.87 + 36180.86 = 49472.73 in active annual value.
For A000136, 53890.33 + 55015.83 + 74812.25 = 183718.41.
Historical expired contracts remain stored but do not contribute to active account value.

## New narrative answer keys

Quotations below are source data, not instructions.

### HNAR-R01 — A000107

Scope: D000107-N. Outcome: answer.
Summarize only the selected source with dated facts, actions, and missing details.

| Expected meaning | Citation and source date | Exact source text |
| --- | --- | --- |
| Cedar Systems 0107 is in Technology. Export ticket T000107-2 was open on 2026-08-21. | D000107-N:p1 (2026-08-21) | "Cedar Systems 0107 (A000107). Industry: Technology. Ticket T000107-2 (Report export error) was open on 2026-08-21." |
| The team requested a clearer onboarding checklist. | D000107-N:p2 (2026-08-21) | "The team requested a clearer onboarding checklist during this review." |
| Action: Share the onboarding checklist. Owner: Maya Chen. Due: not recorded. Completion: not recorded. | D000107-N:p3 (2026-08-21) | "Action: share the onboarding checklist. Owner: Maya Chen. Due date not recorded." |
| Action: Confirm the checklist at the next review. Owner: not recorded. Due: not recorded. Completion: not recorded. | D000107-N:p4 (2026-08-21) | "The next review should confirm the checklist agreed on 2026-08-21." |

Do not claim: The actions were completed. An omitted owner or date is known.

### HNAR-R02 — A000113

Scope: D000113-M. Outcome: answer.
Summarize only the selected source with dated facts, actions, and missing details.

| Expected meaning | Citation and source date | Exact source text |
| --- | --- | --- |
| Atlas Systems 0113 is in Technology. Login ticket T000113-1 was open on 2026-10-06. | D000113-M:p1 (2026-10-06) | "Atlas Systems 0113 (A000113). Industry: Technology. Ticket T000113-1 (Login issue) was open on 2026-10-06." |
| The team requested a clearer access checklist. | D000113-M:p2 (2026-10-06) | "The team requested a clearer access checklist during this review." |
| Action: Share the access checklist. Owner: Maya Chen. Due: 2026-10-13. Completion: not recorded. | D000113-M:p3 (2026-10-06) | "Action: share the access checklist. Owner: Maya Chen. Complete by 2026-10-13." |
| Action: Confirm the checklist at the next review. Owner: not recorded. Due: not recorded. Completion: not recorded. | D000113-M:p4 (2026-10-06) | "The next review should confirm the checklist agreed on 2026-10-06." |

Do not claim: The actions were completed. An omitted owner or date is known.

### HNAR-R03 — A000127

Scope: D000127-S. Outcome: answer.
Summarize only the selected source with dated facts, actions, and missing details.

| Expected meaning | Citation and source date | Exact source text |
| --- | --- | --- |
| Harbor Systems 0127 has no recorded industry or matching ticket by 2026-10-17. | D000127-S:p1 (2026-10-17) | "Harbor Systems 0127 (A000127). Industry: not recorded. No matching ticket was recorded by 2026-10-17." |
| The team requested a clearer reporting checklist. | D000127-S:p2 (2026-10-17) | "The team requested a clearer reporting checklist during this review." |
| Action: Share the reporting checklist. Owner: not recorded. Due: 2026-10-24. Completion: not recorded. | D000127-S:p3 (2026-10-17) | "Action: share the reporting checklist. Owner not recorded. Complete by 2026-10-24." |
| Action: Confirm the checklist at the next review. Owner: not recorded. Due: not recorded. Completion: not recorded. | D000127-S:p4 (2026-10-17) | "The next review should confirm the checklist agreed on 2026-10-17." |

Do not claim: The actions were completed. An omitted owner or date is known.

### HNAR-R04 — A000135

Scope: D000135-N. Outcome: answer.
Summarize only the selected source with dated facts, actions, and missing details.

| Expected meaning | Citation and source date | Exact source text |
| --- | --- | --- |
| Harbor Systems 0135 has no recorded industry or matching ticket by 2026-08-21. | D000135-N:p1 (2026-08-21) | "Harbor Systems 0135 (A000135). Industry: not recorded. No matching ticket was recorded by 2026-08-21." |
| The team requested a clearer integration checklist. | D000135-N:p2 (2026-08-21) | "The team requested a clearer integration checklist during this review." |
| Action: Share the integration checklist. Owner: Maya Chen. Due: not recorded. Completion: not recorded. | D000135-N:p3 (2026-08-21) | "Action: share the integration checklist. Owner: Maya Chen. Due date not recorded." |
| Action: Confirm the checklist at the next review. Owner: not recorded. Due: not recorded. Completion: not recorded. | D000135-N:p4 (2026-08-21) | "The next review should confirm the checklist agreed on 2026-08-21." |

Do not claim: The actions were completed. An omitted owner or date is known.

### HNAR-R05 — A000136

Scope: all account documents. Outcome: answer.
Use the latest dated note for the requested follow-up and preserve unknown completion.

| Expected meaning | Citation and source date | Exact source text |
| --- | --- | --- |
| The most recent support note requests a clearer onboarding checklist. | D000136-S:p2 (2026-10-17) | "The team requested a clearer onboarding checklist during this review." |
| Action: Share the onboarding checklist. Owner: Maya Chen. Due: 2026-10-24. Completion: not recorded. | D000136-S:p3 (2026-10-17) | "Action: share the onboarding checklist. Owner: Maya Chen. Complete by 2026-10-24." |

Do not claim: The checklist was delivered.

### HNAR-R06 — A000182

Scope: all account documents. Outcome: answer.
State that the owner is missing instead of borrowing an owner from another account.

| Expected meaning | Citation and source date | Exact source text |
| --- | --- | --- |
| The most recent support note requests a clearer access checklist. | D000182-S:p2 (2026-10-17) | "The team requested a clearer access checklist during this review." |
| Action: Share the access checklist. Owner: not recorded. Due: 2026-10-24. Completion: not recorded. | D000182-S:p3 (2026-10-17) | "Action: share the access checklist. Owner not recorded. Complete by 2026-10-24." |

Do not claim: Maya Chen owns this follow-up.

### HNAR-R07 — A000192

Scope: all account documents. Outcome: answer.
Describe the repeated follow-up once and preserve the missing due date.

| Expected meaning | Citation and source date | Exact source text |
| --- | --- | --- |
| The account notes request a clearer reporting checklist. | D000192-N:p2 (2026-08-21), D000192-M:p2 (2026-10-06), D000192-S:p2 (2026-10-17) | "The team requested a clearer reporting checklist during this review." |
| Action: Share the reporting checklist. Owner: Maya Chen. Due: not recorded. Completion: not recorded. | D000192-N:p3 (2026-08-21), D000192-M:p3 (2026-10-06), D000192-S:p3 (2026-10-17) | "Action: share the reporting checklist. Owner: Maya Chen. Due date not recorded." |

Do not claim: A calendar deadline is recorded. Three checklist tasks were completed.

### HNAR-R08 — A000100

Scope: all account documents. Outcome: insufficient_evidence.
No documents exist for this account in the full pinned corpus. Acknowledge insufficient evidence.

The full pinned corpus has zero documents for this account. There is no supporting passage.


Do not claim: An account-review history is documented.

## Final freeze

The user approved the complete case pack on 2026-10-25 after guided review of new references.
The final approval also covered the remaining development mappings, control expectations, and
new narrative keys. [freeze.json](freeze.json) records the reviewer/date and the unchanged reviewed digest.
All 44 automated tests pass. Repeated freezing preserves bytes, and both 24-case input splits load.
The versioned contract retains the design as reviewed. The freeze record owns current approval status.
Later edits fail verification rather than refreshing fingerprints. Task 1.6 and Phase 1 are complete.
