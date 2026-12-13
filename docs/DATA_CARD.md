# Data card

## Source

`data/raw/customer-support-tickets.csv` is the real support-ticket corpus used by the pipeline. DVC tracks the processed artifacts and deterministic splits.

## Pipeline

1. Read the raw CSV.
2. Filter to English tickets.
3. Normalize subject/body whitespace.
4. Normalize queue and priority labels.
5. Drop rows with a blank body or label (a blank subject is allowed).
6. Remove exact duplicates of the normalised ticket text.
7. Merge queues with fewer than 5 training rows into `Other`.
8. Create a stratified, group-aware 70/15/15 split.

Run `make data` or `dvc repro ingest clean dedupe split`.

## Recorded audit

The current audit artifact is `reports/data_audit.json` (data version `data-v2`):

- Raw rows (all languages): `61,765`
- English rows: `28,260`
- Rows with a blank body or label removed: `5,301`
- Duplicate tickets removed: `4,514`
- Train / validation / test: `16,622 / 3,562 / 3,562`
- Validation: 27 of 27 checks passed (`reports/data_validation.json`)

`data-v1` (release v0.1.0) also dropped tickets with a blank subject, which gave
`14,643 / 3,138 / 3,138` rows. In `data-v2` a blank subject is allowed (11.7 % of tickets)
because the body alone carries the request.

## Label coverage

The English split contains ten real queue labels plus `Other`. Priority labels in the English data are `medium`, `high`, and `low`; `critical` and `very_low` are not present in the English corpus even though the raw all-language schema documents five priority levels.

## Intended use

Queue routing, priority triage, retrieval grounding, incident monitoring, and human-reviewed support drafting.

## Risks and limitations

- Class imbalance across queues and priorities.
- The English-only filter removes non-English customers.
- Missing `critical` and `very_low` English examples limit priority recall for those classes.
- Distribution drift across time, products, and customer cohorts.
- Human review remains mandatory for every outbound reply.
