# Support Copilot: MLOps report

What we used, where, why, and every experiment, model and evaluation behind the deployed
models. All numbers come from the files named next to them (`reports/*.json`, the MLflow
store `mlflow.db`, git tags), so any of them can be checked live.

---

## 1. Summary

Support Copilot reads incoming support tickets, routes each one to one of **10 queues**,
ranks its **priority** (high / medium / low), drafts a reply grounded in **25 FAQ
articles**, and flags **incident spikes**. A human agent reviews every reply before it is
sent.

The ML lifecycle around it:

| Concern | Tool | Where in the repo |
|---|---|---|
| Code versioning, reviews, releases | **Git + GitHub** | annotated tags `data-v*`, `model-*-v*`, `v*` |
| Data + model versioning, pipeline | **DVC** | `dvc.yaml` (13 stages), `dvc.lock`, `params.yaml`, `.dvc/config` |
| Experiment tracking, model registry | **MLflow** | `mlflow.db`, `mlartifacts/`, `src/copilot/utils/mlflow_utils.py`, `src/copilot/registry/promote.py` |
| Orchestration, scheduling, continuous training | **Prefect** | `src/copilot/orchestration/flows.py`, `serve.py` |
| Packaging and deployment | **Docker + Compose**, GHCR registry | `Dockerfile` (targets `serve`, `pipeline`), `docker-compose.yml`, `deploy/`, `scripts/deploy.sh` |
| CI/CD | **GitHub Actions** | `.github/workflows/ci.yml`, `model-gate.yml`, `docker.yml`, `cd.yml` |
| Production monitoring and alerts | **Prometheus + Grafana**, structured JSON logs | `src/copilot/monitoring/telemetry.py`, `monitoring/` |
| Analysis | **Jupyter** | `notebooks/01_eda.ipynb`, `notebooks/02_experiments.ipynb` |
| Data validation | custom checks (27) | `src/copilot/data/validate.py` → `reports/data_validation.json` |
| Drift monitoring | **Evidently** | `src/copilot/monitoring/drift.py` → `reports/drift_report.json` |
| Quality | **pytest** (123 tests), **ruff** | `tests/`, `pyproject.toml` |

Deployed models (MLflow registry `@champion`, version 7, git tags `model-queue-v7` and
`model-priority-v7`):

| Task | Test macro F1 | Novel-ticket macro F1 | First baseline (v5) |
|---|---|---|---|
| Queue (10 classes) | **0.823** | 0.469 | 0.711 |
| Priority (3 classes) | **0.847** | 0.554 | 0.734 |

The headline result is not only the score. The pipeline caught that a large part of that
score comes from memorising near-duplicate tickets, and it now measures and gates on the
hard part separately (see §7.3).

---

## 2. The lifecycle at a glance

```
                 ┌──────────────────── Prefect flow "training-pipeline" (weekly, or on demand) ──────────────────────┐
                 │                                                                                                    │
 raw CSV ─DVC─▶  ingest ▶ clean ▶ dedupe ▶ split ▶ validate ▶ train@queue ▶ train@priority ▶ evaluate ▶ rag_eval ▶ incident_eval
 (DVC remote)                                   (27 checks)        │               │                                  │
                 │                                                 ▼               ▼                                  │
                 │                                     MLflow: parent run + child run per candidate, lineage tags      │
                 │                                     registry: new version ─▶ @challenger                            │
                 │                                                                                                    │
                 │   quality gate (CI's script) ─▶ promote new @challenger if it passes ─▶ @champion (+@previous)     │
                 │                                       └─▶ re-score open tickets in the app                         │
                 │   drift report (Evidently) ─▶ reports/pipeline_run.json + Prefect artifact                         │
                 └────────────────────────────────────────────────────────────────────────────────────────────────────┘
 Prefect flow "drift-monitor" (daily): drift on live tickets ─▶ alert (or retrain) when the sample is large enough
 Prefect flow "feedback-retrain" (on demand): agent corrections ─▶ retrain ─▶ same promotion gates
 Prefect flow "ingest-new-data": data/incoming/*.csv ─▶ validate ─▶ data/raw/batches + dvc add ─▶ training-pipeline
 Prefect flow "continuous-training" (daily): new data / ≥ 50 corrections / degradation ─▶ the right flow above

 Docker:  serve image ─▶ app :8501, API :8000        pipeline image ─▶ MLflow :5001, Prefect :4200, scheduler
 GitHub:  ci.yml (lint, dvc dag, tests) · model-gate.yml (gates + metric diff on PRs) · docker.yml (build both images)
          cd.yml (smoke test ─▶ GHCR ─▶ staging on main, production on v* after approval, auto-rollback)
 Monitor: API ─▶ JSON logs + /metrics ─▶ Prometheus (7 alerts) ─▶ Grafana dashboard

 Diagrams (Mermaid) of all of this: docs/ARCHITECTURE.md
```

---

## 3. Tools: what, where, why

### 3.1 Git and GitHub

- **What:** code history, pull requests, CI, and **annotated tags that pin every release**:
  `data-v1`, `data-v2` (split hashes in the tag message), `model-queue-v5/v7`,
  `model-priority-v5/v7` (registry version, test F1, MLflow run id), and `v0.1.0`,
  `v0.2.0`, `v0.3.0` (bundling one data tag and one model tag per task).
- **Where:** `scripts/release.py` (`make release VERSION=x.y.z`). It refuses a dirty tree or
  a commit where `dvc status` is not clean, so every tag can be rebuilt.
- **Why:** git alone cannot store 3 GB of model artifacts, but it can store *pointers*
  (`dvc.lock` hashes, run ids). `git checkout model-queue-v7 && dvc pull` restores that exact
  model.

### 3.2 DVC: data and pipeline versioning

- **What:** an 11-stage pipeline (`dvc.yaml`). Each stage declares its code, data and
  parameters, and DVC hashes all of them, so `dvc repro` re-runs **only what changed**.

  | Stage | Output |
  |---|---|
  | `ingest → clean → dedupe → split` | `data/splits/{train,val,test}.csv`, `reports/data_audit.json` |
  | `validate` | `reports/data_validation.json` (stops the pipeline on any failed check) |
  | `train@queue`, `train@priority` (`foreach`) | `models/<task>_model/`, metrics, per-class report, confusion matrix, training curve |
  | `evaluate` | `reports/metrics_summary.json` |
  | `build_faq_index`, `rag_eval` | FAISS index, `reports/rag_eval.json` |
  | `simulate_stream`, `incident_eval` | `reports/stream_eval.json`, `reports/incident_metrics.json` |

- **Where:** `dvc.yaml`, `dvc.lock` (hashes of every input and output), `params.yaml` and
  `configs/train_<task>.yaml` (hyper-parameters as DVC params), remote in `.dvc/config`.
- **Why:**
  - Data and models are too large for git (`models/` is 481 MB, `mlartifacts/` 2.9 GB).
  - Metrics and plots are stored with `cache: false`, so they live in git, and
    `dvc metrics diff main`, `dvc params diff main` and `dvc plots diff main` compare any two
    experiments. CI posts that diff on every pull request.
  - Reproducibility: the same `dvc.lock` gives the same splits and the same models. In this
    session the pipeline was re-run on the host and inside the Docker `pipeline` container,
    and DVC reported every stage up to date in both: same hashes in both environments.

### 3.3 MLflow: experiment tracking and model registry

- **What:** 7 experiments and **75 runs** so far (queue 26, priority 19, incidents 16 of
  which 5 come from rebuilding the incident evaluation in this iteration, support-copilot 7,
  rag 6, smoke 1). Each training is a **parent run** with a **child run
  per candidate model**.
  - Params: the full `configs/train_<task>.yaml`, seed, split sizes, ensemble weights.
  - Metrics: `val_*` per candidate, per-epoch curves for the transformer, and `test_*`
    only for the selected model (including `test_novel_macro_f1` and `test_seen_macro_f1`).
  - Lineage tags: `git_commit`, `git_branch`, `git_dirty`, `git_describe`,
    `data_fingerprint` plus the md5 of each split, Python version, platform.
  - Artifacts: confusion matrix PNG, per-class report, label distribution, and the model as
    an MLflow **pyfunc**, so `mlflow models serve -m models:/support-copilot-queue@champion` works.
- **Registry and aliases:** training registers a new version and moves only `@challenger`.
  `make promote TASK=queue` moves `@champion` **only if** the challenger:
  1. clears `f1_gate` = 0.70 macro F1,
  2. clears `promotion.novel_f1_gate` = 0.40 on novel tickets, and
  3. does not regress more than `max_regression` = 0.005 against the current champion.

  The old champion keeps `@previous_champion`, so `make rollback` is a single alias swap.
  Every decision and its reasons go to `reports/promotion_<task>.json` and to a tag on the
  registry version.
- **Where:** `src/copilot/models/train.py`, `src/copilot/utils/{mlflow_utils,lineage}.py`,
  `src/copilot/registry/promote.py`.
- **Why:** DVC answers "which data and code produced this file". MLflow answers "which of
  the 75 attempts was best, and why", and it holds the deployment state (aliases) separately
  from training. Aliases replace the deprecated "stages" API.

### 3.4 Prefect: orchestration (added in this iteration)

- **What:** five flows (`src/copilot/orchestration/flows.py`):

  | Flow | Steps | Trigger |
  |---|---|---|
  | `training-pipeline` | `dvc pull` → 6 `dvc repro` tasks → quality gate → promote each **new** challenger → re-score open tickets → drift → optional `dvc push` | cron Sunday 02:00 (Europe/Paris), `make pipeline` |
  | `drift-monitor` | Evidently report → alert, or retrain with `auto_retrain`, only if the live sample has ≥ 200 tickets | cron daily 06:00 |
  | `feedback-retrain` | retrain on agent corrections → promotion gates | on demand |
  | `ingest-new-data` | validate each CSV dropped in `data/incoming/` (columns, labels, language, empty text, duplicates) → accepted: `data/raw/batches/` + `dvc add` (new data version) → `training-pipeline`; rejected: `data/incoming/rejected/` with a reasons file | on demand, or by CT |
  | `continuous-training` | checks four triggers (new data, ≥ 50 new agent corrections, drift on ≥ 200 live tickets, live accuracy < 0.70 on ≥ 50 reviewed) and runs the matching flow; degradation without new labels only alerts. Decision in `reports/ct_decision.json` | cron daily 07:00 |

- **Why an orchestrator on top of DVC:** DVC knows *what* is stale, but it has no schedule,
  no retries, no conditional "promote only if the gate passed", no post-deployment steps
  (re-scoring open tickets) and no run history UI. Prefect adds exactly those and calls DVC
  for the build. The two tools do not overlap.
- **Why Prefect and not Airflow or Dagster:**
  - Plain Python decorators on the functions we already had. No DAG files, and no scheduler,
    webserver or metadata database to run just to execute a flow: it also runs with no server.
  - Runs on our Python 3.9 environment (Prefect 3.4.25) with no dependency conflicts
    (`pip check` clean).
  - Airflow would need its own Postgres, scheduler and webserver for a 2-task-per-week
    workload.
- **Design decisions worth explaining:**
  - Stages run **sequentially**: `dvc repro` holds a repository lock, and an unchanged stage
    is skipped in about 0.4 s (measured).
  - Promotion is attempted **only when `@challenger` ≠ `@champion`**. Calling it on a re-run
    with nothing retrained would have overwritten the real v7 promotion record with
    "rejected: already champion". This is covered by a test.
  - A failed gate **fails the flow run** (red in the UI) and blocks promotion, but the run
    summary is still written (`reports/pipeline_run.json` and a Prefect markdown artifact).
  - The drift monitor needs ≥ 200 live tickets before it acts. The current report flags
    drift on 53 live tickets against 16,622 training tickets; at that size, a few dozen
    tickets almost always look different. The run records it and takes no action.
  - Retries: `dvc pull`/`push` 2× (network), DVC stages 1×.
- **Verified:** a full run on the host (2 min; only the changed incident stages re-ran), and
  a run inside the `pipeline` container reporting to the containerised Prefect server
  (7 s, everything up to date). The scheduler container registered the three deployments
  with their cron schedules.

### 3.5 Docker and Docker Compose

- **What:** one `Dockerfile` with two targets that share a cached base layer (Python 3.9,
  pinned serving dependencies, and the `all-MiniLM-L6-v2` embedder baked in so containers
  start offline):
  - `serve` (default): app or API, non-root user, healthcheck. Models, FAQ index and reports
    are **mounted read-only**, never baked in, so one image serves any model version.
  - `pipeline`: adds DVC, Prefect, Evidently and git, for training and orchestration.
- **Compose:** `docker compose up` starts the app (:8501) and API (:8000) on a shared
  database volume. `--profile mlops` adds MLflow UI (:5001), Prefect server (:4200) and the
  scheduler; `docker compose run --rm pipeline` runs one training flow.
- **A non-obvious detail:** MLflow stores artifact locations as absolute host paths. The
  MLOps containers therefore mount the project **at the same absolute path** as on the host,
  so existing and new runs resolve in both places. Verified: the containerised
  MLflow UI lists all experiments and opens the v7 champion's artifacts.
- **Why:** identical environments for training and serving (the pins in
  `requirements-serve.txt` match the training venv, so pickled models load exactly), and a
  one-command start for the jury, a teammate or a server.

### 3.6 GitHub Actions: CI/CD

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | every push and PR | ruff; `dvc dag` (pipeline definition valid); flows import and build their schedules; 123 tests (data-dependent ones skip on a fresh checkout) |
| `model-gate.yml` | push and PR to `main` | `scripts/check_model_gate.py` on the committed metrics; on PRs, `dvc metrics diff` and `dvc params diff` vs `main` in the job summary |
| `docker.yml` | every push and PR; tags `v*` | builds `serve` and `pipeline` images (GitHub Actions layer cache), validates the compose file; on a release tag pushes both to GHCR |

**Why:** the model gate makes "a PR cannot merge a model below the bar" a rule, not a habit.
The Docker job catches a broken dependency pin before it reaches a server.

### 3.6b CD: staging, production, rollback

`cd.yml` builds the serving image and **smoke-tests the running container** on every push
(`/health` reports the environment, Swagger `/docs` and `/openapi.json` are served, missing
key → 401, no models → clean 503 that is counted in `/metrics` and logged). On `main` it
publishes `ghcr.io/<owner>/support-copilot:staging` and deploys to **staging**; on a `v*` tag
it publishes `:prod` / `:<tag>` and deploys to **production** after a manual approval (GitHub
environment with required reviewers). Deploy jobs run `scripts/deploy.sh` on a self-hosted
runner on the deployment host, enabled by the `DEPLOY_ENABLED` repository variable.

`scripts/deploy.sh <env>` keeps the replaced image as `<env>-previous`, health-checks the new
one (`status: ok` and the right environment within 120 s) and **rolls back automatically**;
`make deploy-rollback ENV=prod` does it by hand. Environments: dev (local), staging
(:18501/:18000), prod (:8501/:8000 + monitoring), each its own compose project and database.
Tested: a deliberately broken image was rolled back automatically. Guide: `docs/DEPLOYMENT.md`.

### 3.7 Evidently: drift monitoring

`src/copilot/monitoring/drift.py` compares live tickets (SQLite) with the training split
on subject length, body length, predicted queue and priority (Evidently's data drift
preset; a PSI fallback if Evidently fails). Output: `reports/drift_report.json`, shown on
the admin "Data & drift" page and consumed by the `drift-monitor` flow.

### 3.8 Prometheus and Grafana: production monitoring

The API logs every prediction and every error as a JSON line (`logs/predictions.jsonl` and
stdout; the ticket text is never logged) and exposes `/metrics`: request counts, latency
histogram, errors by status, predicted label counts, confidence, review share, the served
model's offline F1 and registry version, drift state, and **live accuracy computed from agent
confirmations and corrections**. Prometheus scrapes it every 15 s and evaluates 7 alert rules
whose thresholds are the training gates (API down, 5xx > 5 %, p95 > 1 s, review share > 50 %,
drift on ≥ 200 tickets, live accuracy < 0.70, served model below the gates). Grafana shows a
provisioned 20-panel dashboard. Figures and the retraining procedure:
`docs/MONITORING_REPORT.md`.

---

## 4. Data

**Source:** a public synthetic multilingual customer-support ticket dataset
(`data/raw/customer-support-tickets.csv`, 61,765 rows, tracked by DVC).

**Pipeline** (`src/copilot/data/pipeline.py`):
1. keep English
2. normalise whitespace, queue names and priority labels
3. drop rows with a blank body or label (5,301)
4. remove exact duplicates of the normalised text (4,514)
5. merge queues with fewer than 5 rows into `Other`
6. stratified, **group-aware** 70/15/15 split, so duplicates never straddle train and test

**Validation:** 27 checks (`reports/data_validation.json`, all passing): required
columns, no blank body or label, priority on the documented scale, single language, no
duplicates inside a split, **no exact leakage between train/val/test**, every queue has
≥ 5 training rows, and every val/test queue is also in train.

| Data version | Rule change | Train / val / test |
|---|---|---|
| `data-v1` (v0.1.0) | blank subjects dropped | 14,643 / 3,138 / 3,138 |
| `data-v2` (v0.2.0, current) | blank subject allowed (11.7 % of tickets): the body carries the request | **16,622 / 3,562 / 3,562** |

Label balance (`reports/data_audit.json`): `technical_support` 4,800 down to
`general_inquiry` 239 (20×). Priority: medium 6,794, high 6,421, low 3,407. The English data
contains no `critical` or `very_low` tickets.

---

## 5. Evaluation protocol (applies to every experiment)

1. **Model selection on validation, test touched once.** Every candidate is scored on val;
   only the winner is scored on test. The test number is therefore an unbiased estimate,
   not a number we tuned towards.
2. **Macro F1 as the main metric.** With a 20× imbalance, accuracy rewards ignoring small
   queues. Macro F1 weighs `general_inquiry` as much as `technical_support`. Accuracy and
   weighted F1 are logged alongside.
3. **The novel-ticket slice.** For each test ticket we measure the TF-IDF cosine to its
   closest train/val ticket. Below `eval.novelty_threshold` = 0.6 it is **novel** (31 % of
   test). The other 69 % are paraphrases of a known ticket, and their labels agree 95 %+ of
   the time. We report both slices and **gate on the novel one** (≥ 0.40).
4. **Per-class reports and confusion matrices** for every champion (DVC plots, MLflow
   artifacts).
5. **Fixed seed** (`seed: 42`) for splits, models and samples.
6. **Cross-validation of the final recipe.** 5-fold stratified CV on train + val (DVC stage
   `cross_validate`, MLflow experiment `support-copilot-cv`) measures how stable the score is
   across partitions (§7.0).

---

## 6. Experiments, in order

All run ids are in `mlflow.db` (`make mlflow-ui` → http://127.0.0.1:5001).

### 6.1 Round 1: setup and smoke test (4 Nov)

- `support-copilot-smoke`: one run to prove tracking and registry work end to end
  (registry `support-copilot-smoke` v1).
- First TF-IDF + logistic regression / multinomial Naive Bayes / SGD runs for both tasks
  (registry v1–v3). These logged models but **no metrics**, a gap we closed in the next
  round by logging every metric under fixed names.

### 6.2 Round 2: linear baselines (5 Nov, data-v1)

| Run | Queue val / test F1 | Priority val / test F1 |
|---|---|---|
| TF-IDF + logistic regression | 0.342 / 0.333 | 0.532 / 0.520 |
| + class weights | 0.487 / 0.478 | 0.570 / 0.578 |
| TF-IDF + linear SVM | 0.566 / 0.560 | 0.569 / 0.560 |

Class weights alone gained +0.15 on queue, the first sign that the small queues decide the
macro score.

### 6.3 Round 3: first transformer (5 Nov)

| Run | Queue val / test F1 | Priority val / test F1 |
|---|---|---|
| fine-tuned `distilbert-base-uncased` | 0.278 / 0.262 | 0.469 / 0.467 |

Worse than every linear model. We kept it in MLflow as evidence rather than deleting it.

### 6.4 Round 4: tuned TF-IDF, first champion (5 Nov) → release v0.1.0

The TF-IDF features were reworked (word 1–3-grams, large vocabulary, SGD with log loss).
The exact feature settings of this round were not logged as MLflow params; today the
full config is logged on every run.

| Run | Queue val | Priority val | Test (winner only) |
|---|---|---|---|
| TF-IDF + linear SVM | 0.691 | 0.692 | |
| TF-IDF + SGD (log loss) | 0.697 | 0.698 | queue **0.711** → registry v5 |
| TF-IDF ensemble | 0.697 | 0.712 | priority **0.734** → registry v5 |

Both v5 models became `@champion` and were tagged `model-*-v5` and `v0.1.0`.
Measured retrospectively on the novel slice: queue 0.424, priority 0.512.

### 6.5 Round 5: data-v2 re-baseline (16 Nov)

Same TF-IDF + SGD recipe on data-v2 (registry v6):

| | Test macro F1 | Novel | Seen-like |
|---|---|---|---|
| queue v6 | 0.748 | **0.374** | 0.892 |
| priority v6 | 0.751 | 0.445 | 0.879 |

The overall score went up, but queue v6 scored **below the 0.40 novel gate**. This is the
case the novel slice was introduced for: a model that looks better overall but is weaker
on genuinely new tickets.

### 6.6 Round 6: transformer, properly configured (16 Nov)

`roberta-base`, fixed training recipe (lr 3e-5, warm-up 6 %, label smoothing 0.05,
max length 256, early-stopping patience 2): **val 0.332, test 0.327, novel 0.296** after
2 of 4 epochs (about 40 min per task on Apple MPS). Stopped and recorded as
`queue-roberta-base-finetune (stopped)`, run `b079faa8`.

**Why transformers lost here:**
- *Observed:* 69 % of test tickets have a near-duplicate in training, and nearest-neighbour
  lookup exploits that directly.
- *Our hypothesis:* the labels of this synthetic dataset are only weakly tied to the
  semantics of the text, so a model that generalises meaning has little to gain. Both
  transformers were trained for few epochs on limited hardware, so they are not tuned to
  their best; the result is "not worth the cost here", not "transformers cannot work".

### 6.7 Round 7: kNN ticket-memory ensemble, current champion (16 Nov) → release v0.2.0

Four candidates and their blend, all scored on validation (`reports/metrics_<task>.json`,
`candidates_val_macro_f1`):

| Candidate (val macro F1) | Queue | Priority |
|---|---|---|
| `tfidf_sgd`: word 1–3-gram TF-IDF + SGD | 0.704 | 0.726 |
| `knn_char`: 15 nearest by char 3–5-gram TF-IDF, similarity^10 vote | 0.752 | 0.796 |
| `knn_word`: 15 nearest by word 1–2-gram TF-IDF, similarity^4 vote | 0.747 | 0.790 |
| `knn_embedding`: 5 nearest by `all-MiniLM-L6-v2`, similarity^10 vote | 0.703 | 0.759 |
| **ensemble** (soft vote, weights tuned on val, simplex grid step 0.1) | **0.781** | **0.810** |

Learned weights:
- queue: tfidf_sgd 0.4, knn_char 0.3, knn_embedding 0.2, knn_word 0.1
- priority: knn_word 0.4, knn_char 0.3, knn_embedding 0.3 (TF-IDF SGD got weight 0)

After selection, the memory members are refit on train+val. Test results, measured once:

| | Macro F1 | Accuracy | Novel (31 %) | Seen-like (69 %) |
|---|---|---|---|---|
| **queue v7** | **0.823** | 0.826 | 0.469 | 0.959 |
| **priority v7** | **0.847** | 0.850 | 0.554 | 0.972 |

Promotion (`reports/promotion_*.json`): both v7 passed all three gates against the v5
incumbents and became `@champion`; v5 kept `@previous_champion`. Tagged `model-*-v7`,
released as `v0.2.0`. `v0.3.0` (23 Nov) added product features (sign-in, API, Docker) and
left data and models unchanged.

**Why the ensemble works:** three similarity views make different mistakes:
- character n-grams are robust to typos and inflections,
- word n-grams capture vocabulary,
- embeddings match paraphrases written with different words.

The ensemble beats the best single view by +0.03 (queue) and +0.014 (priority) on
validation.

### 6.8 Per-class results of the champions (test)

Queue (`reports/per_class_queue.json`):
- Best: `billing_and_payments` (F1 0.91)
- Weakest: `product_support` (0.80) and `general_inquiry` (0.79, recall 0.65 on 51
  tickets, the smallest class)
- Macro precision is 0.87 against recall 0.79: the model is conservative on small queues,
  which suits a review-before-send product.

Priority (`reports/per_class_priority.json`): high 0.85, medium 0.86, low 0.83 (low has
the lowest recall, 0.78).

### 6.9 Experiment journey at a glance (queue, macro F1)

| Model | Val | Test | Novel |
|---|---|---|---|
| TF-IDF + logistic regression | 0.342 | 0.333 | |
| DistilBERT | 0.278 | 0.262 | |
| RoBERTa-base (stopped) | 0.332 | 0.327 | 0.296 |
| TF-IDF + SGD, v5 (data-v1) | 0.697 | 0.711 | 0.424 |
| TF-IDF + SGD, v6 (data-v2) | 0.704 | 0.748 | 0.374 ✗ gate |
| **kNN ensemble, v7** | **0.781** | **0.823** | **0.469** |

---

## 7. Other evaluations

### 7.0 Cross-validation of the champion recipe

`python -m copilot.models.cross_validate --task <task>` (`make cv`, DVC stage
`cross_validate@<task>`): the train + val pool (20,184 tickets) is split into 5 stratified
folds; in each, every ensemble member is refit on 4 folds, the champion's blend weights are
applied, and the 5th fold is scored. The test split is not used. One MLflow parent run per task,
one nested run per fold; `reports/cv_<task>.json`; plots in `notebooks/02_experiments.ipynb`.

| Task | CV macro F1 (5 folds) | CV novel macro F1 | Best single member (CV) | Val (training run) | Held-out test | MLflow run |
|---|---|---|---|---|---|---|
| queue | **0.775 ± 0.007** | 0.421 ± 0.007 | 0.754 (knn_char) | 0.781 | 0.823 | `3caa3f95` |
| priority | **0.793 ± 0.006** | 0.510 ± 0.011 | 0.780 (knn_char) | 0.810 | 0.847 | `e9b1c68e` |

Reading:
- The standard deviation is under one F1 point: the result does not depend on a lucky split.
- The ensemble beats its best single member in every fold.
- CV agrees with the **validation** score of the training run; the held-out **test** score is
  higher because the production model's memory is refit on train + val (25 % more past
  tickets), so fewer test tickets are novel (31 % vs ~38 % in a CV fold). The CV figure is the
  conservative estimate.

### 7.0b Confidence and the review threshold

On the 500 replayed test tickets, 56.8 % have both confidences ≥ 0.70: those are right
**99.3 %** (queue) and **98.9 %** (priority) of the time. The 43.2 % below the threshold are
right only 46.8 % / 56.0 % of the time and go to an agent. This justifies `review_threshold`
= 0.70 and gives the production baseline for the *ManyLowConfidencePredictions* alert
(`docs/MONITORING_REPORT.md`).

### 7.1 RAG (grounded reply drafts)

The retriever embeds the ticket with `all-MiniLM-L6-v2`, searches a FAISS index over 25 FAQ
articles (k = 4), and drafts the reply extractively from the passages, citing their FAQ
ids. Evaluated on 40 test tickets (`reports/rag_eval.json`):

| Metric | Value |
|---|---|
| top-1 retrieved FAQ matches the ticket's queue | 0.50 |
| top-3 contains a matching FAQ | 0.775 |
| grounded rate (every draft cites a retrieved passage) | **1.00** |
| mean latency | 0.04 ms |

History (MLflow `support-copilot-rag`, 6 runs): 3 tickets (smoke) → 40 tickets with top-1
0.35 / top-3 0.55 → 0.75 / 0.825 later the same day while the retriever was developed
(the change itself was not recorded as a param) → 0.50 / 0.775 on data-v2.

The data-v2 drop comes from a different 40-ticket sample: with n = 40 the 95 % margin on a
proportion near 0.5 is about ±0.15, so these numbers show the order of magnitude, not a
precise ranking. Grounding is the property we guarantee; the agent reviews every draft.

### 7.2 Incident detection (rebuilt in this iteration)

The detector clusters tickets per queue over time with DBSCAN (eps = 0.3 × 60-minute
window ≈ 18 min, min 5 tickets) and compares volumes with a rolling baseline.

**Problems found while adding orchestration, now fixed:**
1. The `simulate_stream` stage replayed **all 3,562 test tickets with a 3-second sleep
   each (~3 hours)** and wrote them into the **product ticket database**. It had never
   actually run under DVC (it was absent from `dvc.lock`), so the problem stayed hidden
   until the orchestrator ran the whole pipeline.
   - It now replays a 500-ticket sample offline into a sandbox SQLite file, with no delay,
     and refuses to write to the product database (tested).
   - Runtime: 3.4 min instead of ~3 h.
2. Without a clock, every replayed ticket had the same timestamp, so the whole stream
   looked like one incident. Tickets now arrive as a seeded Poisson process (mean gap
   10 min).
3. There was no ground truth. Two **labelled incidents** are now injected: 25
   `technical_support` tickets and 12 `billing_and_payments` tickets, each within 5 minutes.
4. The old `spike_precision` only looked at clusters that contained a spike, so false alarms
   never lowered it. A new `cluster_precision` counts every cluster.

Result (`reports/incident_metrics.json`, 537 events over ~3.5 simulated days):

| Metric | Value |
|---|---|
| labelled incidents found (recall) | **2 / 2 = 1.00** |
| clusters raised | 3 |
| cluster precision (clusters that are real incidents) | **0.67** (1 false alarm: 5 organic `technical_support` tickets close together) |

### 7.3 Stream replay (classification under replay conditions)

The same 500 replayed tickets, classified one by one as in production
(`reports/stream_eval.json`): queue macro F1 **0.768**, priority **0.801**. That is
consistent with the full-test numbers given the smaller sample, where small queues have
only a handful of tickets.

### 7.4 Drift

Latest report: 53 live tickets vs 16,622 training tickets. All 4 features are flagged
(body length score 0.50, queue 0.25). The live tickets are mostly demo and replayed
tickets, and 53 is far too few to trust, which is why the drift monitor requires ≥ 200
before acting.

---

## 8. Governance and human in the loop

- **Confidence threshold:** predictions below `review_threshold` = 0.70 go to the "Needs
  review" queue instead of being auto-routed.
- **No silent fallbacks:** if a model is missing, the ticket is stored as `unclassified` /
  `very_low` with zero confidence. The app never invents labels or tickets.
- **Every outbound reply is confirmed by an agent;** actions are audited per signed-in user.
- **Feedback loop:** agent corrections are stored → `feedback-retrain` flow → same gates.
- **Rollback:** `make rollback TASK=queue` (alias swap, no retraining).

---

## 9. Reproducing any result

```bash
git checkout v0.2.0 && dvc pull     # exact data + models of that release
dvc repro                           # rebuilds only what is missing or stale
make metrics BASE=v0.1.0            # metric deltas between two releases
make plots  BASE=v0.1.0             # confusion matrices + curves side by side
make mlflow-ui                      # every run, param, curve and artifact
make pipeline                       # the full orchestrated lifecycle
make from-scratch                   # no DVC remote: Hugging Face download (md5-checked) -> every stage
docker compose --profile mlops up --build   # the same, in containers, with UIs
```

---

## 10. Limitations and next steps

- **Novel tickets are the weak spot** (queue 0.47, priority 0.55). Next:
  - active learning on low-confidence tickets,
  - a transformer fine-tuned for more epochs on a GPU, as an ensemble member rather than a
    replacement.
- **Synthetic, English-only data:** 33k German tickets are unused; there are no
  `critical` or `very_low` examples.
- **Memory models grow with the data** (≈ 250 MB per task).
- **Local infrastructure:** the DVC remote is a local folder and MLflow uses SQLite. For a
  team, both move to shared storage (S3/MinIO, a Postgres-backed MLflow server). The code
  already reads `COPILOT_MLFLOW_TRACKING_URI` and the DVC remote is one line in `.dvc/config`.
- **CI cannot retrain:** GitHub runners do not have the data (local DVC remote). With a
  cloud remote, the weekly Prefect run could equally be a scheduled GitHub Actions job.
- **Alerts are not routed:** Prometheus evaluates them and Grafana lists them; an
  Alertmanager with an e-mail or Slack receiver is the next step.
- **One host:** staging and prod run on the same Docker host, separated by compose project,
  ports and volumes.

---

## Appendix: demo script (about 5 minutes; the full 10-minute script is docs/PRESENTATION_GUIDE.md)

1. `make pipeline`: show DVC skipping up-to-date stages, the gate passing, and promotion
   skipped with "no new challenger".
2. Prefect UI (:4200): run history, task timeline, the markdown summary, and the
   three scheduled deployments.
3. MLflow UI (:5001): the `support-copilot-queue` experiment; compare the five child runs
   of the v7 parent; open the registry with `@champion` / `@challenger` /
   `@previous_champion`.
4. `make metrics BASE=v0.1.0`: the metric diff between the two releases, straight from git.
5. `docker compose --profile mlops up`: the same stack in containers.
6. GitHub → Actions: the CI, model-gate and Docker workflows on the latest push.
