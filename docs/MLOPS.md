# MLOps guide

Code is versioned by **git**, data and model binaries by **DVC**, experiments and the
model registry by **MLflow**, and every release is pinned by **annotated git tags**.
CI enforces lint, tests, pipeline validity and the model quality gates.

```
raw CSV ──dvc──▶ ingest ▶ clean ▶ dedupe ▶ split ▶ validate ──▶ train@queue ─┐
                                                   (27 data checks)   train@priority ─┴▶ evaluate
                                                                        │
                                       MLflow: parent run + child run per candidate,
                                       per-epoch curves, confusion matrix, lineage tags
                                                                        │
                                       registry: new version ─▶ @challenger
                                                                        │  make promote (gates)
                                                                        ▼
                                                          @champion  (+ @previous_champion)
```

## 1. Reproduce everything

```bash
source .venv/bin/activate
dvc pull          # data + model artifacts from the DVC remote
dvc repro         # re-runs only the stages whose code, data or params changed
```

No DVC remote at hand (e.g. a fresh clone on another machine)? `make from-scratch` downloads
the raw corpus from Hugging Face (its md5 is checked against the `.dvc` file, so it is the same
data version), then `dvc repro --force` rebuilds every stage and `make gate` checks the result:
one command from nothing to gated models.

`dvc repro` is the single entry point (the Makefile targets are thin wrappers). Every stage
declares its code, data and params, so DVC knows exactly what is stale:

| Stage | Input | Output |
|---|---|---|
| `ingest → clean → dedupe → split` | raw CSV, `params.yaml: language, seed, split, min_queue_count` | `data/splits/*.csv`, `reports/data_audit.json` |
| `validate` | splits | `reports/data_validation.json` (fails the pipeline on any violation) |
| `train@queue`, `train@priority` | splits, `configs/train_<task>.yaml`, `params.yaml: seed, eval` | `models/<task>_model/`, `reports/metrics_<task>.json`, plots |
| `cross_validate@queue`, `cross_validate@priority` | train+val splits, champion blend weights | `reports/cv_<task>.json` (5-fold stratified CV, MLflow experiment `support-copilot-cv`) |
| `evaluate` | both models, test split | `reports/metrics_summary.json` |
| `build_faq_index`, `rag_eval` | `data/faq/*.md` | `data/faq_index/`, `reports/rag_eval.json` |
| `simulate_stream`, `incident_eval` | test split, both models, `params.yaml: incident` | `reports/stream_eval.json`, `reports/incident_metrics.json` |

`simulate_stream` replays 500 test tickets through the champions into a sandbox SQLite file
(never the product database), on a Poisson clock, with two labelled incidents injected so
the detector's recall and cluster precision are measured against ground truth.

Metrics and plots are stored with `cache: false`, so they live in git and can be compared
across any two commits.

## 2. Run an experiment

1. Create a branch: `git switch -c exp/<idea>`.
2. Change a hyper-parameter in `configs/train_<task>.yaml` (or code).
3. `dvc repro` (or `make train-queue`).
4. Compare against `main`:
   ```bash
   make params     # dvc params diff main
   make metrics    # dvc metrics diff main --all
   make plots      # dvc plots diff main -> dvc_plots/index.html (confusion matrix, training curve)
   make mlflow-ui  # per-epoch curves, candidate comparison, artifacts
   ```
5. Commit `dvc.lock`, `reports/*.json`, configs; `dvc push`. The PR shows the metric delta
   in the *Model gate* workflow summary.

For quick TF-IDF-only iterations outside DVC: `make train-fast TASK=queue`.

## 3. What is tracked in MLflow

Each training run is a **parent run** (`<task>-train`) with **child runs** per candidate
(`tfidf_sgd`, `transformer`, `blend`).

- **Params**: every value from `configs/train_<task>.yaml`, seed, split sizes, blend weights.
- **Metrics**: per-epoch `train_loss`, `val_macro_f1`, `val_accuracy` (step = epoch);
  `val_*` for each candidate; `test_*` for the champion only, including
  `test_novel_macro_f1` (see §5).
- **Tags (lineage)**: `git_commit`, `git_branch`, `git_dirty`, `git_describe`,
  `data_fingerprint` + md5 of each split, Python version and platform.
- **Artifacts**: confusion matrix PNG, per-class report, label distribution, and the model
  as an MLflow **pyfunc** (`mlflow models serve -m models:/support-copilot-queue@champion`).

## 4. Registry and promotion (champion / challenger)

- Training registers a new version and moves the **`@challenger`** alias to it. It never
  touches `@champion`.
- `make promote TASK=queue` moves **`@champion`** only if the challenger
  1. clears `f1_gate` and `promotion.novel_f1_gate` in `params.yaml`, and
  2. does not lose more than `promotion.max_regression` macro F1 against the champion.
  The old champion keeps **`@previous_champion`**. The decision and its reasons go to
  `reports/promotion_<task>.json` and to a tag on the registry version.
- `make rollback TASK=queue` swaps `@champion` back to `@previous_champion`.
- The app serves `models/<task>_model/` (the DVC output of the checked-out commit) and falls
  back to `models:/support-copilot-<task>@champion`. It never falls back to a toy model.

## 5. Honest evaluation: the novel-ticket slice

About 45 % of test tickets are paraphrases of a training ticket (TF-IDF cosine ≥ 0.6),
and their labels agree 95 %+ of the time. A model that memorises therefore looks better
than it is. Every report also includes the macro F1 on **novel** tickets (closest
train/val ticket below `eval.novelty_threshold`). The champion has to clear
`promotion.novel_f1_gate` on that slice as well.

## 6. Versioning with git tags

| Tag | Meaning | Created |
|---|---|---|
| `data-v<N>` | a new DVC data version (split hashes in the tag message) | when the split hash changes |
| `model-<task>-v<R>` | commit whose `dvc.lock` produced MLflow registry version `R` | each release |
| `v<MAJOR.MINOR.PATCH>` | release bundling the data and model tags above | each release |

```bash
python scripts/release.py --version 0.2.0   # dry run
make release VERSION=0.2.0                  # create the annotated tags
git push origin --tags && dvc push          # publish code pointers + artifacts
git checkout model-queue-v7 && dvc pull     # restore exactly that model later
```

The release script refuses to tag a dirty tree or a commit where `dvc status` is not clean,
so every tag can be reproduced with `dvc pull && dvc repro`.

## 7. CI

- `ci.yml`: ruff, `dvc dag` (pipeline definition is valid), flows import, pytest. Tests that
  need local artifacts (models, MLflow store) skip on a fresh checkout.
- `docker.yml`: builds the `serve` and `pipeline` images, validates the compose file
  (all profiles), pushes the pipeline image to GHCR on release tags.
- `cd.yml` (CD): builds and smoke-tests the serving container, publishes it to GHCR
  (`:staging` on `main`, `:prod` + `:<tag>` on `v*`), then deploys to the staging / production
  environments with health check and automatic rollback. See `docs/DEPLOYMENT.md`.
- `model-gate.yml`: `scripts/check_model_gate.py` on the committed metrics, plus
  `dvc metrics diff` / `dvc params diff` against `main` in the job summary.

## 8. Orchestration (Prefect)

DVC knows *what* is stale; Prefect decides *when* the pipeline runs and *what happens after
it*. The flows live in `src/copilot/orchestration/flows.py`:

| Flow | Steps | Trigger |
|---|---|---|
| `training-pipeline` | `dvc pull` → `dvc repro` validate, train@queue, train@priority, evaluate, rag_eval, incident_eval → quality gate → promote each **new** @challenger → re-score open tickets → drift report → optional `dvc push` | Sundays 02:00, `make pipeline` |
| `drift-monitor` | Evidently drift report on live tickets; alert (or retrain with `--auto-retrain`) only when the live sample has ≥ 200 tickets | daily 06:00, `make drift-monitor` |
| `feedback-retrain` | retrain on agent corrections → promotion gates | on demand, `make feedback-retrain` |
| `ingest-new-data` | validate each CSV in `data/incoming/` (schema, labels, languages, empty text) → accepted batches to `data/raw/batches/` + `dvc add`, rejected ones to `data/incoming/rejected/` with the reasons → `training-pipeline` | on demand / by CT, `make ingest-new-data` |
| `continuous-training` | decides whether to retrain: new data → `ingest-new-data`; ≥ 50 new corrections → `feedback-retrain`; drift (≥ 200 rows) or live accuracy < 0.70 without new labels → alert only | daily 07:00, `make ct` / `make ct-dry-run` |

Design rules:
- Stages run sequentially: `dvc repro` holds a repository lock, and an unchanged stage is
  skipped in under a second anyway.
- Promotion is only attempted when `@challenger` differs from `@champion`, so a re-run with
  nothing retrained never overwrites the last promotion record.
- A failed quality gate fails the flow run (visible in the UI) and blocks promotion; the run
  summary is still written to `reports/pipeline_run.json` and shown as a Prefect artifact.
- Network steps (`dvc pull`/`push`) retry twice; DVC stages retry once.

```bash
make prefect-ui      # http://127.0.0.1:4200
make orchestrate     # registers the schedules and waits for them (long-running)
make pipeline        # one run now, without the scheduler
```

## 9. Containers

One `Dockerfile`, two targets: `serve` (app + API, models mounted read-only) and
`pipeline` (+ DVC, Prefect, Evidently, git). `docker compose up` starts the product;
`docker compose --profile mlops up` adds MLflow (:5001), the Prefect server (:4200) and the
scheduler; `docker compose --profile mlops run --rm pipeline` runs one training flow.

The MLOps containers mount the project at the same absolute path as on the host: DVC needs
the git repository, and MLflow stores artifact locations as absolute paths, so runs logged
on the host and in a container point to the same files. `COPILOT_MLFLOW_TRACKING_URI` overrides
`params.yaml` when a tracking server is used instead.

The `Docker` workflow builds both targets on every push and PR; the serving image is
published and deployed by the `CD` workflow.

## 10. Human feedback loop

1. Agents correct routing or priority in the UI; corrections are stored in SQLite.
2. `make retrain TASK=<queue|priority>` appends them to the training split and retrains.
3. The result goes to `reports/retrain_<task>.json`; promotion still goes through the gates.

## 11. Environments and deployment

dev (local / `docker compose up`), staging (`make deploy-staging`, ports 18501/18000) and prod
(`make deploy-prod`, 8501/8000 + monitoring) are separate compose projects configured by
`deploy/<env>.env`. `scripts/deploy.sh` health-checks every deploy and rolls back
automatically; `make deploy-rollback ENV=prod` rolls back by hand. Full guide:
`docs/DEPLOYMENT.md`.

## 12. Monitoring

The API writes one structured JSON line per prediction and per error, and exposes Prometheus
metrics at `/metrics` (traffic, latency, errors, predicted labels, confidence, review share,
served-model F1, drift state, live accuracy from agent feedback). Prometheus evaluates 7 alert
rules; Grafana shows the provisioned *Support Copilot* dashboard. Figures, alert thresholds
and the retraining procedure: `docs/MONITORING_REPORT.md`.

## Governance

- Support agents keep the final decision; low-confidence predictions go to human review.
- The product path never invents tickets or fallback predictions.
