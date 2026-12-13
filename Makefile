PYTHON ?= python
TASK ?= queue
BASE ?= main
VERSION ?=

.PHONY: setup data validate train train-queue train-priority train-fast evaluate rag stream drift \
        retrain promote rollback gate repro status metrics params plots compare push pull release \
        mlflow-ui mlflow-smoke app demo api user users reclassify outbox docker-build docker-up test lint \
        pipeline pipeline-push drift-monitor feedback-retrain orchestrate prefect-ui \
        docker-build-pipeline docker-mlops docker-pipeline \
        from-scratch download cv ingest-new-data ct ct-dry-run notebooks \
        deploy-staging deploy-prod deploy-rollback monitoring-up monitoring-down

setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

# ---- pipeline (DVC is the single entry point; every stage is cached and reproducible)
download:         ## raw corpus from Hugging Face, md5-checked against the DVC-tracked version
	$(PYTHON) scripts/download_hf_dataset.py

from-scratch:     ## rebuild everything with no cache and no DVC remote: download -> every stage -> gates
	$(PYTHON) scripts/download_hf_dataset.py
	dvc repro --force
	$(PYTHON) scripts/check_model_gate.py

repro:            ## run every stale stage
	dvc repro

data:             ## ingest -> clean -> dedupe -> split -> validate
	dvc repro validate

validate:
	dvc repro validate

train:            ## fine-tune + select champions for both tasks (~40 min/task on Apple MPS)
	dvc repro train@queue train@priority

train-queue:
	dvc repro train@queue

train-priority:
	dvc repro train@priority

train-fast:       ## TF-IDF only experiment, outside DVC (no transformer)
	COPILOT_SKIP_TRANSFORMER=1 $(PYTHON) -m copilot.models.train --task $(TASK)

evaluate:
	dvc repro evaluate

rag:
	dvc repro rag_eval

stream:
	$(PYTHON) -m copilot.incidents.simulate_stream

drift:
	$(PYTHON) -m copilot.monitoring.drift

# ---- orchestration (Prefect): the full lifecycle around `dvc repro`
pipeline:         ## data -> train -> evaluate -> gate -> promote -> re-score -> drift
	$(PYTHON) -m copilot.orchestration.flows training

pipeline-push:    ## same, then `dvc push` if the quality gate passed
	$(PYTHON) -m copilot.orchestration.flows training --push

drift-monitor:    ## drift check; alerts only on a large enough live sample
	$(PYTHON) -m copilot.orchestration.flows drift

feedback-retrain: ## retrain on agent corrections, then the promotion gates
	$(PYTHON) -m copilot.orchestration.flows feedback

ingest-new-data:  ## validate CSV batches dropped in data/incoming/, version them, retrain
	$(PYTHON) -m copilot.orchestration.flows ingest

ct:               ## continuous training: retrain if new data / corrections / degradation
	$(PYTHON) -m copilot.orchestration.flows ct

ct-dry-run:       ## show which CT trigger would fire, run nothing
	$(PYTHON) -m copilot.orchestration.flows ct --dry-run

prefect-ui:       ## Prefect UI on http://127.0.0.1:4200 (run history, logs, schedules)
	prefect server start

orchestrate:      ## long-running scheduler: weekly retrain, daily drift (needs prefect-ui)
	PREFECT_API_URL=http://127.0.0.1:4200/api $(PYTHON) -m copilot.orchestration.serve

# ---- experiment comparison
cv:               ## 5-fold stratified cross-validation of the production recipe (logged to MLflow)
	$(PYTHON) -m copilot.models.cross_validate --task queue
	$(PYTHON) -m copilot.models.cross_validate --task priority

notebooks:        ## re-execute the notebooks in place so their outputs are current
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

status:
	dvc status

metrics:          ## metric deltas vs. $(BASE)
	dvc metrics diff $(BASE) --all

compare:          ## headline metrics vs. $(BASE), e.g. make compare BASE=v0.1.0
	@dvc metrics diff $(BASE) --targets reports/metrics_queue.json reports/metrics_priority.json 2>/dev/null | grep -wE "Path|macro_f1|novel_macro_f1|accuracy"

params:           ## hyper-parameter deltas vs. $(BASE)
	dvc params diff $(BASE)

plots:            ## confusion matrices + training curves vs. $(BASE) -> dvc_plots/index.html
	dvc plots diff $(BASE)

# ---- governance
gate:             ## absolute quality gates on the committed metrics
	$(PYTHON) scripts/check_model_gate.py

promote:          ## move @champion to @challenger if it passes the gates
	$(PYTHON) -m copilot.registry.promote --task $(TASK)

rollback:         ## move @champion back to @previous_champion
	$(PYTHON) -m copilot.registry.promote --task $(TASK) --rollback

retrain:
	$(PYTHON) -m copilot.models.retrain --task $(TASK)

release:          ## make release VERSION=0.2.0 -> annotated data/model/release git tags
	$(PYTHON) scripts/release.py --version $(VERSION) --apply

push:             ## publish data + model artifacts to the DVC remote
	dvc push

pull:
	dvc pull

# ---- tooling
mlflow-ui:
	$(PYTHON) -m copilot.utils.mlflow_ui

mlflow-smoke:
	$(PYTHON) scripts/mlflow_smoke.py

app:              ## web app (sign in with an account created by `make user`)
	streamlit run app/streamlit_app.py

api:              ## REST API on http://127.0.0.1:8000/docs
	uvicorn app.api:api --host 127.0.0.1 --port 8000

user:             ## make user EMAIL=lead@example.com ROLE=admin
	$(PYTHON) -m copilot.auth add --email $(EMAIL) --role $(or $(ROLE),agent)

users:
	$(PYTHON) -m copilot.auth list

reclassify:       ## re-score open tickets with the current champions
	$(PYTHON) -m copilot.models.reclassify

outbox:           ## show replies waiting in the outbox
	$(PYTHON) -m copilot.delivery list

docker-build:
	docker build --target serve -t support-copilot:latest .

docker-up:        ## app :8501 + api :8000 (needs `dvc pull` and COPILOT_API_KEY in .env)
	docker compose up

docker-build-pipeline:
	docker build --target pipeline -t support-copilot-pipeline:latest .

docker-mlops:     ## + MLflow :5001, Prefect :4200 and the scheduler
	docker compose --profile mlops up --build

docker-pipeline:  ## one orchestrated training run in a container
	docker compose --profile mlops run --rm pipeline

# ---- environments (scripts/deploy.sh: health check + automatic rollback; deploy/<env>.env)
deploy-staging:   ## make deploy-staging [IMAGE=ghcr.io/<owner>/support-copilot:staging]
	scripts/deploy.sh staging $(IMAGE)

deploy-prod:      ## make deploy-prod [IMAGE=...]: prod on :8501/:8000 with Prometheus + Grafana
	scripts/deploy.sh prod $(IMAGE)

deploy-rollback:  ## make deploy-rollback ENV=prod -> the previously deployed image
	scripts/deploy.sh $(ENV) --rollback

monitoring-up:    ## Prometheus :9090 + Grafana :3000 next to the local compose stack
	docker compose --profile monitoring up -d

monitoring-down:
	docker compose --profile monitoring stop prometheus grafana

demo:
	COPILOT_DEMO_MODE=1 streamlit run app/streamlit_app.py

test:
	pytest -q

lint:
	ruff check .
