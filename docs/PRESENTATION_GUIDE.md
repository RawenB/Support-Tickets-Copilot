# MLOps presentation guide: the 10-minute live demo

The demo follows the order the brief asks for: **ingestion → training → deployment →
prediction → monitoring**. Each step gives:

- **Run:** what you type (tab 3 unless stated).
- **Show:** what is on screen, and where.
- **Say:** what to explain.
- **Code:** the files to open if the jury asks.

Every command below was run on this machine before being written here.

---

## Before the presentation

### The day before

```bash
cd "/Users/rawen/Documents/4ING/tickets copilot"
source .venv/bin/activate
git switch mlops/orchestration         # or main, once merged
dvc status                             # "Data and pipelines are up to date"
make test                              # all green
grep -q COPILOT_API_KEY .env || echo "COPILOT_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" >> .env
make docker-build                      # serving image
make deploy-prod                       # prod on :8501/:8000 + Prometheus :9090 + Grafana :3000
make deploy-staging                    # staging on :18501/:18000
```

### 15 minutes before: 4 terminal tabs (`source .venv/bin/activate` in each)

| Tab | Command | Browser |
|---|---|---|
| 1. MLflow | `make mlflow-ui` | http://127.0.0.1:5001 |
| 2. Prefect | `make prefect-ui` | http://127.0.0.1:4200 |
| 3. Demo | `export PREFECT_API_URL=http://127.0.0.1:4200/api` | (your typing tab) |
| 4. Spare | | |

`PREFECT_API_URL` makes flow runs from tab 3 appear in the Prefect UI of tab 2.

Browser tabs, in demo order: Prefect UI · MLflow UI · GitHub → Actions (latest **CD** run) ·
http://localhost:8000/docs · http://localhost:3000 (Grafana) · http://localhost:9090/alerts.

Editor: pin `docs/ARCHITECTURE.md` (Markdown preview shows the Mermaid diagrams),
`dvc.yaml`, `params.yaml`, `src/copilot/orchestration/flows.py`, `.github/workflows/cd.yml`,
`scripts/deploy.sh`, `monitoring/prometheus/alerts.yml`.

Prepare the demo batches: `python scripts/make_demo_batch.py` (writes 2 CSVs in `data/incoming/`).

---

## 0. Architecture (45 s)

**Show:** `docs/ARCHITECTURE.md` preview, first diagram (or the slide).

**Say:** "Five boxes: data versioned by DVC; training tracked in MLflow; Prefect decides when
things run; a Docker image serves the API; Prometheus and Grafana watch it. GitHub Actions
covers CI, CD to staging and production, and Prefect covers continuous training."

---

## 1. Ingestion of new data (1 min 30)

**Run:**
```bash
ls data/incoming/                                        # demo_valid_batch.csv, demo_invalid_batch.csv
python -m copilot.orchestration.flows ingest --no-retrain
cat data/incoming/rejected/demo_invalid_batch.csv.reasons.json
git diff --stat data/raw/batches.dvc                     # the data version changed
```

**Show:** the terminal, then the `ingest-new-data` run in the Prefect UI (one
`validate-batch` task per file, the summary artifact).

**Say:** "New labelled tickets arrive as CSV files. The flow validates each one: columns,
blank text, labels, priority values. The broken file is rejected with its reasons; the valid
one lands in `data/raw/batches/` and is versioned with `dvc add`, so the dataset has a new hash
that git pins. The DVC `ingest` stage appends the batches to the base corpus."

Then the continuous-training decision:

```bash
make ct-dry-run
```

**Say:** "Every day this check decides: new data → ingest and retrain; 50 new agent
corrections → retrain on them; drift or an accuracy drop without new labels → only an alert,
because retraining on the same labels cannot fix drift."

**Code:** `flows.py` → `validate_batch`, `ingest_new_data`, `continuous_training`;
`params.yaml` → `ct:`.

---

## 2. Training and experiment tracking (2 min 30)

**Run:**
```bash
make pipeline
```

**Show:** the terminal: DVC re-runs `ingest`, `clean`, `dedupe` because the raw data changed;
the demo batch only repeats known tickets, so after deduplication the data is identical and
**every later stage is skipped**; the quality gate passes; promotion says "no new challenger".
Then the run's task timeline in the Prefect UI.

**Say:** "`dvc.yaml` declares 13 stages with their code, data and params; DVC only re-runs
what changed. Prefect wraps it with retries, the quality gate, promotion, re-scoring and the
drift check. One command rebuilds everything from nothing: `make from-scratch` downloads the
data from Hugging Face, checks its md5 against DVC and runs every stage."

**Show (MLflow, tab 1):**
1. Experiment `support-copilot-queue`: the v7 parent run → its 5 child runs → *Compare*:
   tfidf_sgd 0.70, knn_char 0.75, knn_word 0.75, knn_embedding 0.70, **ensemble 0.78** (val).
2. Experiment `support-copilot-cv`: 5 nested fold runs, macro F1 **0.775 ± 0.007** (queue).
3. *Models* → `support-copilot-queue`: aliases `@champion`, `@challenger`, `@previous_champion`.

**Say:** "Candidates are chosen on validation, the test set is used once. Test macro F1 is
0.82 on queue and 0.85 on priority, but 69 % of test tickets paraphrase a training ticket, so we
also report novel tickets, 0.47 and 0.55, and the promotion gate checks both. 5-fold
cross-validation shows the score is stable to under one point."

*(If asked)* `notebooks/02_experiments.ipynb`: candidate chart, CV plot, confidence curve.
`notebooks/01_eda.ipynb`: class imbalance, near-duplicates.

---

## 3. Deployment (2 min)

**Show:** GitHub → Actions → latest **CD** run: *build-and-smoke-test* (the container is
started and `/health`, `/docs`, `/metrics`, 401 and 503 are checked), then publish to GHCR.

**Say:** "A push to `main` publishes the image as `:staging` and deploys staging. A `v*` tag
publishes `:prod` and waits for a manual approval before deploying production. The deploy job
runs on our machine through a self-hosted runner."

**Run:**
```bash
make deploy-staging
cat deploy/history-staging.log
```

**Show:** `deploying … to staging`, the health line with `"environment":"staging"`, `deploy ok`.

**Say:** "Staging and production are separate compose projects with their own ports and
databases. Each deploy keeps the previous image; if `/health` is not ok within two minutes it
rolls back on its own. We tested it with a broken image: the log shows `deploy FAILED` then
`automatic rollback ok`. By hand: `make deploy-rollback ENV=prod`. For models, the rollback is
an MLflow alias swap: `make rollback TASK=queue`."

**Code:** `.github/workflows/cd.yml`, `scripts/deploy.sh`, `deploy/*.env`, `Dockerfile` (targets).

---

## 4. Prediction (1 min 30)

**Show:** http://localhost:8000/docs (production API, Swagger).

**Run in Swagger:** *Authorize* → paste `COPILOT_API_KEY` from `.env` → `POST /predict` →
*Try it out*:

```json
{"subject": "Charged twice", "body": "My card was billed two times for the same invoice this month."}
```

**Show:** `queue`, `priority`, the two confidences, `needs_review`, and the `x-request-id`
response header. Then `GET /health`: `"environment": "prod"`, `"version": "0.4.0"`.

**Say:** "Below 0.70 confidence the ticket goes to an agent. That threshold is measured:
above it the model is right 99 % of the time, below it about 50 %. Every prediction is logged as
one JSON line with the request id, labels, confidences and latency, but never the text."

**Run:** `docker compose -p copilot-prod logs api --tail 3`

*(Optional, 20 s)* http://localhost:8501: the agent console.

---

## 5. Monitoring (2 min)

**Run:**
```bash
python scripts/send_traffic.py --n 80
```

**Show (Grafana, http://localhost:3000 → *Support Copilot*):**
- *Model quality*: served F1 0.82 / 0.85, novel F1, registry version 7, live accuracy.
- *Traffic and latency*: requests/s, p95 latency, errors (the 3 invalid requests).
- *Predictions*: queue mix, mean confidence against the dashed 0.70 line, review share.
- *Data drift*: drift flag, drifted share, number of live tickets.

**Show (Prometheus, http://localhost:9090/alerts):** the 7 rules, green or pending.

**Say:** "Prometheus scrapes `/metrics` every 15 seconds. The alert thresholds are the training
gates: served model below F1 0.70 or novel F1 0.40, live accuracy from agent corrections below
0.70, more than half the tickets going to review, drift on at least 200 live tickets, errors,
latency. Drift is computed daily by Evidently; today it flags drift on 53 tickets, which we
deliberately ignore below 200. When an alert is backed by new labels, the continuous-training
flow retrains, and the new model must pass the same gates before it becomes champion."

**Code:** `src/copilot/monitoring/telemetry.py`, `monitoring/prometheus/alerts.yml`,
`docs/MONITORING_REPORT.md`.

---

## 6. Close (15 s)

"Every number shown is reproducible: `git checkout v0.2.0 && dvc pull` restores a release,
`make from-scratch` rebuilds it from the public dataset."

---

## After the demo: undo the demo batch

```bash
git checkout data/raw/batches.dvc && dvc checkout data/raw/batches
rm -rf data/incoming
dvc repro validate        # back to "Data and pipelines are up to date"
```

---

## Questions the jury may ask

| Question | Short answer |
|---|---|
| Why DVC and MLflow, both? | DVC versions files and the pipeline (what produced this file). MLflow compares attempts and holds the deployment state (aliases). |
| Why Prefect and not Airflow? | Python decorators on existing functions, no separate scheduler, webserver and database, works on Python 3.9. Airflow is heavy for a handful of scheduled flows. |
| Why an orchestrator if DVC has a pipeline? | DVC has no schedule, retries, conditional logic (promote only if the gate passes), post-deployment steps or run history. |
| Why kNN and not a transformer? | Measured: DistilBERT 0.28 and RoBERTa 0.33 val F1 against 0.78 for the ensemble. Most tickets paraphrase earlier ones, which lookup exploits directly. |
| Is 0.823 inflated by duplicates? | Partly, so novel tickets are reported separately (0.469) and gated. Exact duplicates cannot cross splits. CV gives a conservative 0.775. |
| Why is CV lower than test? | For the test score the memory is refit on train + val (25 % more tickets), so fewer test tickets are novel (31 % vs 38 %). CV matches the validation score. |
| How do you avoid test-set overfitting? | Selection on validation; the test set is used once, for the winner only. |
| What happens if a new model is worse? | The gate rejects it; the reason is in `reports/promotion_*.json` and on the registry version; the flow run is red. |
| How do you roll back? | Image: `make deploy-rollback ENV=prod` (automatic on a failed health check). Model: `make rollback TASK=queue`, an alias swap. |
| When do you retrain? | Weekly full pipeline; daily CT check on new data, new corrections, drift and live accuracy. Without new labels it only alerts. |
| How do you know the model is still good in production? | Live accuracy from agents' confirmations and corrections, the review share, and drift, all in Grafana with alerts. |
| Where are the environments? | dev (local), staging (:18501/:18000), prod (:8501/:8000), each its own compose project, config in `deploy/`. |
| What would you change for real production? | Shared storage (S3/MinIO DVC remote, Postgres-backed MLflow, `COPILOT_MLFLOW_TRACKING_URI`), Alertmanager to e-mail or Slack, a separate production host. |

---

## If something goes wrong on stage

| Symptom | Fix |
|---|---|
| Nothing appears in the Prefect UI | In that tab: `export PREFECT_API_URL=http://127.0.0.1:4200/api` |
| "Can't connect to Prefect API" | Prefect UI not running: `unset PREFECT_API_URL` (runs without a server) or restart tab 2 |
| `deploy.sh`: "COPILOT_API_KEY is not set" | Add it to `.env` (see "The day before") |
| Swagger returns 401 | *Authorize* with the key from `.env` |
| Grafana panels empty | Run `python scripts/send_traffic.py`; panels use 5-minute windows |
| `ingest` says "No new batch" | `python scripts/make_demo_batch.py` again |
| Port already in use (8000, 8501, 3000) | Another stack is up: `docker compose -p copilot-prod stop` or `docker compose stop` |
| `dvc status` not clean before the demo | `git status`, revert the change, or `make pipeline` |
