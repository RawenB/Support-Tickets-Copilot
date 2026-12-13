# Architecture

Support Copilot triages customer-support tickets. For each ticket it predicts the **queue** and the
**priority**, drafts a grounded reply (RAG over the FAQ), and detects incident spikes. This page
describes how the ML system around it is built, deployed and monitored.

## 1. System overview

```mermaid
flowchart LR
  subgraph DATA["Data (DVC)"]
    HF[("Hugging Face<br/>customer-support-tickets")] --> RAW["data/raw/*.csv<br/>+ data/raw/batches/"]
    INC["data/incoming/<br/>(new labelled CSV)"] -->|ingest-new-data flow<br/>validate + dvc add| RAW
    RAW --> PIPE["ingest → clean → dedupe<br/>→ split → validate"]
    PIPE --> SPLITS["data/splits/<br/>train · val · test"]
  end

  subgraph TRAIN["Training (DVC stages, tracked in MLflow)"]
    SPLITS --> T["train@queue / train@priority<br/>5 candidates, best on val"]
    T --> CV["cross_validate<br/>5-fold stratified"]
    T --> EV["evaluate<br/>quality gates"]
    T --> MLF[("MLflow<br/>runs + registry<br/>@champion / @challenger")]
    CV --> MLF
  end

  subgraph ORCH["Orchestration (Prefect)"]
    P1["training-pipeline (weekly)"]
    P2["drift-monitor (daily)"]
    P3["continuous-training (daily)"]
    P4["feedback-retrain"]
    P5["ingest-new-data"]
  end
  ORCH -.runs.-> PIPE
  ORCH -.runs.-> T
  ORCH -.promote / rollback.-> MLF

  subgraph SERVE["Serving (Docker image: serve)"]
    API["FastAPI :8000<br/>/predict /tickets /health /metrics"]
    UI["Streamlit :8501<br/>agent console"]
    DB[("SQLite<br/>tickets, feedback")]
    API --> DB
    UI --> DB
  end
  MLF -->|"models/ (dvc pull)"| SERVE

  subgraph MON["Monitoring"]
    LOG["logs/predictions.jsonl<br/>structured JSON"]
    PROM["Prometheus :9090<br/>7 alert rules"]
    GRAF["Grafana :3000<br/>dashboard"]
    EVI["Evidently drift<br/>reports/drift_report.json"]
  end
  API --> LOG
  API -->|scrape /metrics| PROM --> GRAF
  DB -->|live tickets| EVI --> P2
  DB -->|agent corrections| P3
  P3 -->|degradation or new data| P4
```

## 2. CI / CD / CT

```mermaid
flowchart LR
  DEV["git push"] --> CI["ci.yml<br/>ruff · pytest · DVC/params checks"]
  DEV --> GATE["model-gate.yml<br/>metrics vs gates"]
  DEV --> DK["docker.yml<br/>build serve + pipeline images"]
  DEV --> CD["cd.yml<br/>build · smoke test (/health /docs /metrics)"]
  CD -->|main| REG1["GHCR :staging, :sha-…"] --> STG["deploy staging<br/>scripts/deploy.sh"]
  CD -->|tag v*| REG2["GHCR :prod, :vX.Y.Z"] --> APPROVE{{"manual approval<br/>(production environment)"}} --> PRD["deploy prod<br/>scripts/deploy.sh"]
  STG -->|unhealthy| RB1["automatic rollback"]
  PRD -->|unhealthy| RB2["automatic rollback"]
  CT["Prefect continuous-training<br/>(daily)"] -->|new data / corrections / degradation| RETRAIN["retrain → gates → @champion"]
```

| Loop | Trigger | What runs | Where |
|---|---|---|---|
| **CI** | every push / PR | lint, unit + API integration tests, DVC and params consistency | `.github/workflows/ci.yml` |
| **Model gate** | every push / PR | committed metrics vs `f1_gate`, `novel_f1_gate` | `.github/workflows/model-gate.yml` |
| **CD** | push to `main` → staging; tag `v*` → prod (approval) | build, smoke-test, publish to GHCR, deploy with health check and rollback | `.github/workflows/cd.yml`, `scripts/deploy.sh` |
| **CT** | daily (Prefect), or new batch in `data/incoming/` | retrain when there is new data, enough agent corrections, or measured degradation | `src/copilot/orchestration/flows.py` |

## 3. Environments

| | dev | staging | prod |
|---|---|---|---|
| How | `make api` / `make app`, or `docker compose up` | `make deploy-staging` / CD on `main` | `make deploy-prod` / CD on `v*` tag |
| Config | `.env` | `deploy/staging.env` | `deploy/prod.env` |
| Ports (UI / API) | 8501 / 8000 | 18501 / 18000 | 8501 / 8000 |
| Compose project | `ticketscopilot` | `copilot-staging` | `copilot-prod` |
| Monitoring | optional (`make monitoring-up`) | off | Prometheus + Grafana |
| `/health` → `environment` | `dev` | `staging` | `prod` |

Each environment has its own database and log volumes, so staging traffic never reaches prod data.

## 4. Code map

| Area | Path | Role |
|---|---|---|
| Data pipeline | `src/copilot/data/` | ingest, clean, dedupe, split, validate (DVC stages) |
| Models | `src/copilot/models/` | `train.py` (candidates + selection), `knn.py`, `blend.py`, `cross_validate.py`, `evaluate.py`, `predict.py` |
| Registry | `src/copilot/registry/` | champion / challenger promotion, rollback |
| Orchestration | `src/copilot/orchestration/` | Prefect flows (`flows.py`) and schedules (`serve.py`) |
| Monitoring | `src/copilot/monitoring/` | Evidently drift, `telemetry.py` (logs + Prometheus), `live_metrics.py` (accuracy from feedback) |
| RAG | `src/copilot/rag/` | FAQ index, grounded reply drafts |
| Incidents | `src/copilot/incidents/` | spike detection, stream replay |
| API / UI | `app/api.py`, `app/streamlit_app.py` | serving |
| Infra | `Dockerfile`, `docker-compose.yml`, `deploy/`, `scripts/deploy.sh`, `monitoring/` | images, environments, Prometheus / Grafana |
| Notebooks | `notebooks/` | EDA, experiments, CV, confidence analysis |

## 5. Technical choices

| Choice | Why |
|---|---|
| **DVC** for data + pipeline | data too large for git; `dvc.lock` pins the exact data, params and code behind every metric; `dvc repro` only reruns stale stages |
| **MLflow** for tracking + registry | one run per training, a child run per candidate; aliases (`@champion`, `@challenger`, `@previous_champion`) make promotion and rollback a pointer move |
| **Prefect** for orchestration | Python-native flows with retries, schedules, run history UI; wraps `dvc repro` instead of duplicating it |
| **kNN ticket-memory ensemble** | ~70 % of tickets paraphrase an earlier one; similarity voting beats a fine-tuned RoBERTa (0.33 val F1) on this data |
| **Macro F1 + novel-ticket slice** | 20× class imbalance; overall F1 rewards memorisation, the novel slice measures generalisation |
| **FastAPI** | typed payloads, automatic OpenAPI / Swagger at `/docs` |
| **Prometheus + Grafana** | standard pull-based metrics, alert rules as code, provisioned dashboard |
| **Evidently** | data and prediction drift reports on live tickets vs the training reference |
| **One Dockerfile, three targets** | `base` → `serve` (slim API/UI) and `pipeline` (DVC + Prefect + MLflow); same dependencies everywhere |
