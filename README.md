# Support Copilot

Support Copilot is an internal support workspace for queue routing, priority triage, human review, grounded FAQ drafts, incident detection, and model governance.

## Prerequisites

- Python 3.9.6
- The raw CSV at `data/raw/customer-support-tickets.csv`
- The local virtual environment in `.venv`

## Run locally

```bash
source .venv/bin/activate
dvc pull           # data + model artifacts from the DVC remote
dvc repro          # ingest -> clean -> dedupe -> split -> validate -> train -> evaluate (+ RAG)
make gate          # quality gates on reports/metrics_*.json
python -m copilot.auth add --email you@example.com --role admin   # first account
make app           # web app on http://localhost:8501
make api           # REST API on http://127.0.0.1:8000/docs
```

Or with Docker: `docker compose up --build` (app on :8501, API on :8000), and
`docker compose --profile mlops up --build` to add MLflow (:5001), Prefect (:4200) and the
scheduler. Accounts, email delivery, the API and Docker are described in `docs/OPERATIONS.md`.

No DVC remote? `make from-scratch` downloads the corpus from Hugging Face (md5-checked
against DVC) and rebuilds every stage and model in one command.

The whole lifecycle is orchestrated by Prefect: `make pipeline` runs data → train → evaluate
→ gate → promote → re-score → drift once; `make orchestrate` schedules it weekly, the drift
monitor and the continuous-training check daily, and `make ingest-new-data` versions and
trains on new labelled CSVs dropped in `data/incoming/`.

| Topic | Document |
|---|---|
| Architecture, CI/CD/CT, environments, technical choices | `docs/ARCHITECTURE.md` |
| MLOps workflow (DVC, MLflow, Prefect, Docker) | `docs/MLOPS.md` |
| Full MLOps report (every experiment and evaluation) | `docs/MLOPS_REPORT.md` |
| Deployment (staging / prod, CD, rollback) | `docs/DEPLOYMENT.md` |
| REST API (Swagger at `/docs`) | `docs/API.md` |
| Monitoring and performance (Prometheus, Grafana, alerts, drift) | `docs/MONITORING_REPORT.md` |
| EDA, experiments, cross-validation, confidence | `notebooks/01_eda.ipynb`, `notebooks/02_experiments.ipynb` |
| 10-minute demo script | `docs/PRESENTATION_GUIDE.md` |

| Model (test, data-v2) | macro F1 | novel-ticket macro F1 |
|---|---|---|
| queue (`model-queue-v7`) | 0.823 (v0.1.0: 0.711) | 0.469 |
| priority (`model-priority-v7`) | 0.847 (v0.1.0: 0.734) | 0.554 |

See `docs/MODEL_CARDS.md` for the models and `docs/MLOPS.md` for the full workflow:
experiments (`make metrics/params/plots`), MLflow tracking, champion/challenger promotion
(`make promote|rollback TASK=queue`), and release tags (`make release VERSION=x.y.z`).

If a model artifact is unavailable, the stream stores predictions as `unclassified` or
`very_low` with zero confidence instead of inventing labels.

## Useful commands

```bash
make lint
make test
make mlflow-ui
make cv                 # 5-fold cross-validation, logged to MLflow
make deploy-staging     # Docker staging environment (health check + rollback)
make deploy-prod        # production + Prometheus :9090 + Grafana :3000
make retrain TASK=queue
```

`make demo` starts the UI with `COPILOT_DEMO_MODE=1`, which only adds an explicit demo label. It does not invent tickets or fall back to demo records.

## Product behavior

- SQLite is the product ticket source. The app never invents fallback tickets.
- Every draft is generated from retrieved FAQ passages and cites real FAQ IDs.
- Human review is mandatory; the agent confirms every outbound reply.
- Tickets go to the review queue when confidence is below `review_threshold` (0.70) or when
  they are unlike any training ticket (TF-IDF similarity below `review_similarity_threshold`, 0.60).
  The models are often confidently wrong on unfamiliar tickets; see `copilot.routing.review`.
- The incidents page uses DBSCAN clusters and a rolling baseline, not hard-coded queue buckets.
- Admin views read real champion metadata, test metrics, data audits, and drift reports.
- Demo fallbacks were removed from the product path.

## Repo layout

- `app/` — Streamlit UI, navigation, and service layer
- `src/copilot/` — data pipeline, models, RAG, incidents, monitoring, orchestration, repository
- `data/` — raw data, DVC-tracked splits, FAQ corpus, SQLite
- `configs/` — routing, training, incident, and RAG configuration
- `reports/` — real data, model, RAG, drift, and incident artifacts
- `notebooks/` — EDA and experiment analysis (executed, outputs included)
- `deploy/`, `scripts/deploy.sh` — staging / prod environments, deploy with rollback
- `monitoring/` — Prometheus config + alert rules, Grafana provisioning and dashboard
- `docs/` — architecture, deployment, API, monitoring report, data card, model cards, MLOps notes

## Verification

```bash
ruff check .
pytest -q
```

Quality gates are configured in `params.yaml` and enforced by `.github/workflows/model-gate.yml`.
