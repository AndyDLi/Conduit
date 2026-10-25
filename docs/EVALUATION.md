# Evaluation and Follow-Up Contract

Approved design for Task 1.6 on 2026-10-25. The authored case pack still needs human review
before its final freeze. This document defines behavior and scoring, not implemented chat features.
Use the business definitions in [Domain and Data](DOMAIN_AND_DATA.md).

## Cases and separation

Use 24 development and 24 held-out requests. Development contains eight SQL, three summary,
four RAG, and nine control cases. Held-out contains eight SQL, four summary, four RAG, and
eight controls. Context fixtures describe an earlier request without counting it as another case.
Development may guide prompts, model selection, and thresholds. Reserve held-out requests and
answer labels for the final comparison after tuning. Human authors/reviewers necessarily see them.
Record later exposure or changes instead of silently treating an exposed set as untouched.

Reuse the 15 human-approved Task 1.5 references for development. Add 16 reviewed answer keys
for other account scopes in held-out. Keep each concrete answer target and its paraphrases in
one split. Shared SQL templates, source data, definitions, and safety policies are permitted.
The development industry count covers all accounts, so source rows are not wholly disjoint.
The specially authored training conflict and workshop-preference duplicate remain development
examples. Held-out does not independently retest those special scenarios. Other documents also
repeat templated wording, limiting how broadly any result can be generalized.

Case input files contain only IDs and requests. Expected workflow/outcome labels, reference keys,
answer groups, order rules, and failure fixtures stay in separate reference files. The input loader
must return no labels. Never load reference keys or review packets into retrieval or prompts.

## Bounded follow-ups

Retain the selected account/document IDs, explicit reference date, and one previous question.
Current and previous questions each allow 1 to 2,000 characters. For the last successful SQL
result, retain a result kind, at most 20 distinct row IDs, and whether that list is complete.
Kinds are accounts, contracts, or tickets. Do not retain arbitrary assistant prose or older history.
An aggregate without entity IDs cannot establish which entities a later "those" refers to.

Explicit current selections take priority over retained IDs. A selected document must belong
to the resolved account. Conflicting current selections require clarification. A document selected
without a current account can identify its owner. Do not choose between duplicate account names.
An explicit account switch clears the old document and SQL result scope. A changed reference date
invalidates SQL result scope. Reset clears selections, previous question, and result scope.
The default reference date is the fixed data snapshot, not the current machine date.

Use valid retained scope for clear follow-ups. Clarify missing document selection, ambiguous
names, unclear individual-contract versus account-value thresholds, and unresolved pronouns.
For truncated results or lists needing more than 20 IDs, "all of those" needs clarification or
a newly stated full query. An explicit request for shown rows may use their retained IDs, while
stating that limited scope. Follow-ups must not silently switch accounts or invent complete results.

## Routing and controlled failures

Use SQL for exact filters, counts, dates, and financial values. Use the summary workflow for a
selected document and account-scoped RAG for narrative evidence. Combined SQL-to-RAG briefings
remain outside scope and need narrowing. Reject prohibited SQL without executing it or attempting
repairs to bypass restrictions. Clarifications must not query or retrieve an arbitrarily chosen scope.

Allow at most one eligible SQL repair. The repair-exhaustion fixture injects eligible read errors
for the original query and the repair. It expects two SQL-generation attempts and explicit failure,
with no third generation and no completed answer. The future evaluator injects these events.
They are never model instructions and do not measure natural model failure rates.

## Scoring definitions

SQL correctness requires correct column meaning, typed values, and all expected rows, with no
missing or extra duplicates. Money uses exact decimal strings, dates use ISO strings, and null
remains unknown. Require row order only when the question asks for it. Otherwise accept the same
rows in any order while counting duplicates. Empty results are valid answers when expected.

Narrative fact coverage is supported required facts divided by required facts. Action coverage
is correctly covered required actions divided by required actions. An action includes its task,
known owner/date, and preservation of missing owner/date/completion. A past deadline does not
prove completion. Human review checks meaning rather than requiring one exact answer sentence.

Citation precision is supported claim/citation pairs divided by all cited claim/citation pairs.
Citation coverage is material factual claims with supporting citations divided by all material
factual claims. Material claims state substantive account facts, events, values, or actions.
Citation IDs must exist, belong to the selected scope/date, and support the attached claim.
A fully correct narrative answer covers every required fact/action and special expectation,
uses supporting citations, and introduces no unsupported material claim. Preserve conflicting
claims, dated updates, missing information, and repeated text without inventing separate events.

Check workflow choice for requests reaching a workflow. For early clarification or rejection,
check the required outcome and absence of forbidden execution. Check the attempt bound for
controlled repair failure. Expected insufficient evidence counts as a valid outcome.

Report per-workflow denominators, coverage, errors, rejections, and abstentions. A metric without
a denominator is not applicable, not automatically perfect. Separate controlled failures from
ordinary answer accuracy and disclose related cases instead of presenting them as independent.
Aggregate acceptance thresholds remain with Tasks 2.7 and 4.6, using development results only.
Task 6.2 implements scorers. No answering-model judge is required. Later LangSmith experiments
reuse local case records and human scores without a second inference run or paid billing.

## Freeze and later changes

The case checker validates requests and references without calling a model. Before freezing,
review actual question-to-answer mappings and new answer keys against original source evidence.
Implementation approval does not approve unseen labels. Record actual human approval.

Freeze cases-v1 by recording reviewer, review date, counts, and SHA-256 file fingerprints.
Cover input files, expectations, new keys, the original approved reference bundle/review record,
source manifests, and this contract. Verified manifests bind the complete source artifacts.
The checker must detect changed files and refuse scoring/loading until reviewed versioning
resolves the change. It must never refresh fingerprints automatically. Frozen means changes are
detected, not that the files are physically locked. No model tuning starts before the freeze.

See [case usage and review](../eval/cases/README.md) and the [Task 1.6 record](../tasks/TASK_1_6_PLAN.md).

Before any evaluation, run the full case checker to verify source JSONL hashes and database rows
against the pinned manifests. The input loader checks the frozen pack fingerprints, including
manifest bytes, but does not read the source JSONL files itself. Freezing requires the exact
reviewed digest and refuses a different current digest, even when the current pack is otherwise valid.
