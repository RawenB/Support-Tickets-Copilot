# MLOps presentation guide

How to run, show and explain each part of the MLOps stack, live. Every command below was
run on this machine before being written here. Each step gives:

- **Run:** what you type.
- **Show:** what is on screen, and where (terminal, browser, editor, GitHub).
- **Say:** what to explain, in a few sentences.
- **Code:** the files to open if asked.
- **Role:** the step's job in the lifecycle.

Total: about 15 minutes. Steps marked *(optional)* can be dropped if time is short.

---

## Before the presentation

### The day before

```bash
cd "/Users/rawen/Documents/4ING/tickets copilot"
source .venv/bin/activate
git switch mlops/orchestration      # or main, once the PR is merged
dvc status                          # must say: Data and pipelines are up to date
make test                           # 109 passed
```

For the Docker part, the API container needs a key in `.env` (the local API does not):

```bash
echo "COPILOT_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" >> .env
docker compose build                # and: make docker-build-pipeline
```

### 15 minutes before: open 4 terminal tabs

Run `source .venv/bin/activate` in every tab.

| Tab | Command | Leave running | Browser |
|---|---|---|---|
| 1. MLflow | `make mlflow-ui` | yes | http://127.0.0.1:5001 |
| 2. Prefect | `make prefect-ui` | yes | http://127.0.0.1:4200 |
| 3. Demo | `export PREFECT_API_URL=http://127.0.0.1:4200/api` | (your typing tab) | |
| 4. App | nothing yet | | http://localhost:8501 later |

`PREFECT_API_URL` makes your flow runs appear in the Prefect UI started in tab 2.

Browser tabs to open in advance:
1. MLflow UI
2. Prefect UI
3. the GitHub repo: Actions page, and the latest successful CI and Docker runs
4. `dvc_plots/index.html` (created in step 2)

In your editor, pin `dvc.yaml`, `params.yaml`, `src/copilot/orchestration/flows.py`,
`src/copilot/registry/promote.py`, `Dockerfile`, `docker-compose.yml`, and
`.github/workflows/`.

**Ports:** the local MLflow (5001) and Prefect (4200) use the same ports as their Docker
versions. Stop tabs 1 and 2 (Ctrl+C) before step 8.

---

## Step 0: the big picture (1 min)

**Show:** the lifecycle diagram in `docs/MLOPS_REPORT.md` §2 (or your slide).

**Say:** "Each tool answers one question:
- Git: which code.
- DVC: which data, and what is stale.
- MLflow: which experiment was best, and which model is deployed.
- Prefect: when the pipeline runs and what happens after.
- Docker: where it runs.
- GitHub Actions: nothing below the bar gets merged."

---

## Step 1: Git and release tags (1 min)

**Run:**
```bash
git log --oneline -8
git tag -n1
```

**Show:** terminal. Point at `data-v2`, `model-queue-v7`, `v0.2.0`.

**Say:** "Git stores code, and pointers to data and models, not the files themselves. Each
release tag bundles one data version and one model version per task. The tag message
records the MLflow run id and the test score."

**Code:** `scripts/release.py`. It refuses to tag if the tree is dirty or `dvc status` is
not clean, so every tag can be rebuilt.

**Role:** traceability. Any version shipped can be named and restored.

---

## Step 2: DVC, the pipeline and data versioning (3 min)

**2a. The pipeline graph**

```bash
dvc dag
```

**Show:** the terminal graph, then `dvc.yaml` in the editor (the `train` stage with
`foreach: [queue, priority]`, its `deps`, `params` and `outs`).

**Say:** "11 stages. Each one declares its code, data and parameters. DVC hashes all of
them in `dvc.lock`, so it knows exactly what is stale."

**2b. Live: DVC detects a change (the best moment of this step)**

Open `configs/train_queue.yaml` and change `char: {k: 15, power: 10}` to `k: 20`. Save.

```bash
dvc status          # only train@queue is stale
dvc params diff     # train.knn.char.k  15 -> 20
git checkout -- configs/train_queue.yaml   # revert
dvc status          # up to date again
```

**Say:** "I changed one hyper-parameter of the queue model. DVC flags only that stage,
not the data stages and not the priority model. `dvc repro` would retrain just that."

**2c. Compare two releases**

```bash
make compare BASE=v0.1.0
make plots BASE=v0.1.0      # then open dvc_plots/index.html in the browser
```

**Show:** queue macro F1 0.711 → 0.823, priority 0.734 → 0.847. In the browser, the
confusion matrices of both versions side by side.

**Say:** "Metrics are committed to git, so any two commits can be compared. CI posts this
same diff on every pull request."

**Code:** `dvc.yaml`, `dvc.lock`, `params.yaml`, `configs/train_*.yaml`, `.dvc/config`
(the remote).

**Role:** reproducible data and pipeline, incremental rebuilds, and comparison of
experiments.

---

## Step 3: data validation (1 min, optional)

**Show:** `reports/data_validation.json` in the editor (`"passed": true`, `"n_checks": 27`)
and `reports/data_audit.json` (61,765 raw → 16,622 / 3,562 / 3,562).

**Say:** "Before training, 27 checks run: no blank fields, no duplicates, and no leakage
between train, validation and test. One failure stops the pipeline."

**Code:** `src/copilot/data/validate.py`, `src/copilot/data/pipeline.py`.

**Role:** a quality gate on the data, before any model is trained.

---

## Step 4: MLflow, experiments and the registry (3 min)

**Show, in the browser at http://127.0.0.1:5001:**

1. **Experiments** → `support-copilot-queue`. Show the list of runs:
   - the early linear models,
   - `queue-distilbert` (0.28),
   - `queue-roberta-base-finetune (stopped)` (0.33),
   - the 16 Nov `queue-train` parent.
2. Expand the latest `queue-train` parent run (0525a2f7). Select its 5 child runs →
   **Compare** → show `val_macro_f1`: tfidf 0.704, knn_char 0.752, knn_word 0.747,
   knn_embedding 0.703, ensemble 0.781.
3. Open the parent run:
   - **Parameters:** the full config.
   - **Metrics:** `test_macro_f1` 0.823 and `test_novel_macro_f1` 0.469.
   - **Tags:** `git_commit` and `data_fingerprint`. This is lineage.
   - **Artifacts:** confusion matrix PNG, and the pyfunc model.
4. **Models** → `support-copilot-queue` → versions 1 to 7. Show the aliases on the
   versions: `@champion` v7, `@challenger` v7, `@previous_champion` v5.

**Say:**
- "75 runs. We kept failures like DistilBERT and RoBERTa as evidence: they lost to a
  nearest-neighbour approach because 69 % of test tickets are paraphrases of a known
  ticket."
- "Training only moves `@challenger`. `@champion` moves only through the promotion gates."
- "Each run records the git commit and the data fingerprint, so we know exactly what
  produced it."

**Code:** `src/copilot/models/train.py` (parent and child runs), `src/copilot/utils/lineage.py`
(tags), `src/copilot/utils/mlflow_utils.py`.

**Role:** experiment tracking and the deployment state of the models.

---

## Step 5: quality gates and promotion (1.5 min)

**Run:**
```bash
make gate
```

**Show:** the table and "Model gate passed". Then `reports/promotion_queue.json` in the
editor: `promoted: true`, challenger v7 at 0.823 against incumbent v5 at 0.711.

**Say:** "Three rules for promotion:
- macro F1 at least 0.70,
- at least 0.40 on novel tickets, the ones with no near-duplicate in training,
- no regression above 0.005 against the current champion.

Registry version 6 had a better overall score than v5, 0.748, but only 0.374 on novel
tickets, so it was never promoted. Rollback is a single alias swap: `make rollback`."

**Do not run** `make promote` or `make rollback` live. They change the real registry, and
v7 is already champion.

**Code:** `scripts/check_model_gate.py` (also run in CI), `src/copilot/registry/promote.py`,
`params.yaml` (`f1_gate`, `promotion:`).

**Role:** governance. A model only reaches users if it clears explicit, versioned rules.

---

## Step 6: Prefect, the orchestrator (3 min)

**6a. One full pipeline run** (tab 3, with `PREFECT_API_URL` exported)

```bash
make pipeline
```

It takes about 10 seconds when nothing is stale.

**Show:** in the terminal, each task logs `Finished in state Completed()`, then
`Model gate passed` and `promoted any: False`. Then in the Prefect UI
(http://127.0.0.1:4200) → **Runs** → the newest run:
- **Graph:** the task chain, `dvc repro validate` → … → `quality-gate` →
  `registry-state` → `drift-check`.
- **Logs:** the DVC output of each stage.
- **Artifacts:** the markdown summary: stages, gate, promotion skipped ("no new
  challenger"), drift.

**Say:** "DVC is the build system: it knows what is stale and skips it. Prefect is the
orchestrator: it decides when to run, retries network steps, and promotes only if the gate
passed and there is a new model. Then it re-scores the open tickets and checks drift. Here
nothing changed, so every stage was skipped and nothing was promoted. Calling promotion
anyway would have overwritten the real promotion record, and a test prevents that."

**6b. The schedules** *(optional)*

```bash
make orchestrate        # Ctrl+C after the UI shows the deployments
```

**Show:** Prefect UI → **Deployments**:
- `weekly-retrain`: Sunday 02:00,
- `daily-drift`: 06:00,
- `on-demand`: feedback retraining.

**6c. Drift monitor**

```bash
make drift-monitor
```

**Show:** the log line "Drift flagged on only 53 live tickets (< 200): recorded, no action".

**Say:** "Evidently compares live tickets with the training data. 53 tickets is too few to
trust, so the flow records the result and does not retrain. Over 200, it alerts."

**Code:** `src/copilot/orchestration/flows.py` (the three flows, `@task` / `@flow`),
`src/copilot/orchestration/serve.py` (schedules), `src/copilot/monitoring/drift.py`,
`tests/test_orchestration.py` (7 tests of the decisions).

**Role:** automation, scheduling, retries, run history, and the link between training and
serving.

---

## Step 7: the product using the model (1 min, optional)

Tab 4:
```bash
make demo        # http://localhost:8501, demo admin, no sign-in
```

**Show:** the Inbox (queue, priority and confidence per ticket), Needs review (below 0.70
confidence), and the admin page **Models & versions** (champion v7, read from MLflow).

Or the API, in tab 3:
```bash
make api &       # then:
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"subject":"Invoice charged twice","body":"I was billed twice this month, please refund."}'
```

Tested answer: `billing_and_payments` at 0.99 confidence, priority `high`.

**Role:** shows the champion model actually serving predictions, with human review.

---

## Step 8: Docker (2 min)

Stop tabs 1 and 2 first (Ctrl+C), because the containers use the same ports.

```bash
docker compose --profile mlops up -d
docker compose --profile mlops ps
```

**Show:**
- `ps`: app, api, mlflow, prefect and orchestrator, all "Up".
- Browser: the app on :8501, MLflow on :5001 (same 75 runs), Prefect on :4200
  (deployments registered by the orchestrator container).
- One training run inside a container:
  ```bash
  docker compose --profile mlops run --rm pipeline
  ```
  Then the new run appears in the containerised Prefect UI.

**Say:**
- "One Dockerfile, two images. `serve` holds the app and API, with models mounted
  read-only, so one image serves any model version. `pipeline` adds DVC, Prefect and
  MLflow."
- "The pipeline container ran the same DVC pipeline and found everything up to date. Same
  hashes, so the same environment."
- "MLflow stores absolute paths, so the project is mounted at the same path inside the
  containers."

**Afterwards:** `docker compose --profile mlops stop` (not `down -v`, which would delete
the ticket database volume).

**Code:** `Dockerfile` (`base`, `pipeline`, `serve` stages), `docker-compose.yml`
(`x-pipeline` anchor, `mlops` profile), `docker/entrypoint.sh`.

**Role:** reproducible environments for training and serving, and a one-command start.

---

## Step 9: GitHub Actions, CI/CD (1.5 min)

**Show, in the browser, the repo's Actions tab:**
- **CI** (`ci.yml`): ruff → `dvc dag` → flows import → 109 tests (95 pass, 14 need data and
  skip on GitHub).
- **Docker** (`docker.yml`): two parallel jobs, `build (serve)` and `build (pipeline)`.
- **Model gate** (`model-gate.yml`): on the pull request into `main`, the job summary shows
  the gate table and `dvc metrics diff` against `main`.

**Say:**
- "Every push is linted, tested, and both images are built. A broken dependency fails here,
  not on a server."
- "On a PR to `main`, the model gate blocks a model below the bar and shows the metric
  change."
- "On a release tag, the images are published to GitHub Container Registry."

**Code:** `.github/workflows/ci.yml`, `model-gate.yml`, `docker.yml`.

**Role:** continuous integration and delivery.

---

## Step 10: reproducibility, in one sentence (30 s)

**Say, without running it:** "`git checkout v0.2.0 && dvc pull` restores the exact data
and models of that release, and `dvc repro` rebuilds only what is missing."

---

## Questions the jury may ask

| Question | Short answer |
|---|---|
| Why DVC and MLflow, both? | DVC versions files and the pipeline (what produced this file). MLflow compares attempts and holds the deployment state (aliases). They answer different questions. |
| Why Prefect and not Airflow? | Python decorators on existing functions, no separate scheduler, webserver and database to run, works on Python 3.9. Airflow is heavy for two scheduled flows. |
| Why do you need an orchestrator if DVC has a pipeline? | DVC has no schedule, retries or conditional logic (promote only if the gate passes), and no post-deployment steps or run history. |
| Why kNN and not a transformer? | Measured, not assumed: DistilBERT 0.28 and RoBERTa 0.33 val F1 against 0.78 for the ensemble. 69 % of test tickets are paraphrases of training tickets, which lookup exploits directly. |
| Is 0.823 inflated by duplicates? | Partly, which is why we report novel tickets separately (0.469) and gate on them. Exact duplicates cannot cross splits (group-aware split, leakage checks). |
| How do you avoid test-set overfitting? | Selection on validation; the test set is used once, for the winner only. |
| What happens if a new model is worse? | The gate rejects it, the reason is written to `reports/promotion_*.json` and tagged on the registry version, and the flow run shows it. |
| How do you roll back? | `make rollback TASK=queue`: an alias swap to `@previous_champion`, no retraining. |
| What does drift monitoring do? | Evidently compares live tickets with the training split daily, and alerts only on a sample of at least 200. |
| Can someone reproduce your results? | `git checkout <tag> && dvc pull && dvc repro`; the pipeline gave the same result in Docker. |
| What would you change for production? | Shared storage: an S3 or MinIO DVC remote and a Postgres-backed MLflow server. The code already reads `MLFLOW_TRACKING_URI`. Then retraining could run in CI. |

---

## If something goes wrong on stage

| Symptom | Fix |
|---|---|
| `make pipeline` runs, but nothing appears in the Prefect UI | In that tab: `export PREFECT_API_URL=http://127.0.0.1:4200/api` |
| `make pipeline` fails: "Can't connect to Prefect API" | The Prefect UI is not running: `unset PREFECT_API_URL` (it then runs without a server) or restart tab 2 |
| "Address already in use" on 5001 or 4200 | The local UI and the Docker UI are both running: stop one |
| The Docker API container exits | `COPILOT_API_KEY` missing in `.env` (see "Before the presentation") |
| `dvc status` is not clean before the demo | A file was edited: `git status`, revert the change, or run `make pipeline` |
| An MLflow page is slow | The first load reads the SQLite store; reload once |
