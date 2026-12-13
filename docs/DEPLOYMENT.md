# Deployment guide

How the serving image gets from a commit to staging and production, how to deploy by hand,
and how to roll back. Architecture and environments: [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. What is deployed

One image, `support-copilot` (Dockerfile target `serve`), runs two services:

| Service | Port (prod) | Command |
|---|---|---|
| `api` | 8000 | FastAPI: `/predict`, `/tickets`, `/health`, `/metrics`, Swagger at `/docs` |
| `app` | 8501 | Streamlit agent console |

The models are **not baked into the image**: they are DVC outputs (`models/`), mounted
read-only from the project folder, so a model promotion does not require a new image and an
image change does not silently change the model. In production Prometheus (:9090) and
Grafana (:3000) run next to them (`monitoring` compose profile).

## 2. Prerequisites on the deployment host

```bash
git clone <repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate && make setup
dvc pull                      # or: make from-scratch (no remote needed, ~1 h)
echo "COPILOT_API_KEY=$(openssl rand -hex 24)" >> .env      # the API refuses to start without it
echo "GRAFANA_ADMIN_PASSWORD=<choose one>" >> .env           # default is admin
```

## 3. Deploy by hand

```bash
make docker-build                         # builds support-copilot:latest
make deploy-staging                       # -> http://localhost:18501, API :18000
make deploy-prod                          # -> http://localhost:8501, API :8000, Grafana :3000

# a published image instead of the local one
make deploy-prod IMAGE=ghcr.io/<owner>/support-copilot:v0.4.0
```

`scripts/deploy.sh <env> [image]` does, in order:

1. load `deploy/<env>.env` (environment name, ports, monitoring on/off);
2. tag the running image `support-copilot:<env>-previous` and the new one `<env>-current`;
3. `docker compose -p copilot-<env> up -d` (each environment is its own compose project with its
   own ticket database and log volumes);
4. **health check**: `/health` must answer `"status":"ok"` (both models loaded) **and**
   `"environment":"<env>"` within `HEALTH_TIMEOUT` seconds (default 120);
5. on failure, **automatic rollback** to `<env>-previous`, then exit 1.

Every deploy and rollback is appended to `deploy/history-<env>.log`.

## 4. Rollback

| What went wrong | Command | Effect |
|---|---|---|
| New image unhealthy | nothing, automatic | previous image redeployed by `deploy.sh` |
| New image healthy but misbehaving | `make deploy-rollback ENV=prod` | `<env>-previous` becomes current again |
| New **model** misbehaving | `make rollback TASK=queue` | MLflow `@champion` moves back to `@previous_champion`; then `dvc checkout` / restart |
| Specific older release | `make deploy-prod IMAGE=ghcr.io/<owner>/support-copilot:v0.3.0` | every release tag stays in GHCR |

Tested: deploying a broken image (`alpine:3.20`) to staging printed `deploy FAILED … automatic
rollback ok`, exited 1, and staging kept serving the previous image.

## 5. Automatic deployment (CD)

`.github/workflows/cd.yml`:

| Event | Build + smoke test | Publish to GHCR | Deploy |
|---|---|---|---|
| any push / PR | yes | no | no |
| push to `main` | yes | `:staging`, `:sha-<commit>` | **staging**, automatic |
| tag `v*` | yes | `:prod`, `:<tag>`, `:sha-<commit>` | **production**, after manual approval |

The smoke test starts the built container and checks: `/health` reports the right environment,
Swagger `/docs` and `/openapi.json` are served, `/predict` rejects a missing key (401), a
prediction without models returns a clean 503 that is counted in `/metrics` and written as a
structured `error` log line.

The deploy jobs run `scripts/deploy.sh` on the deployment host through a **self-hosted runner**
(the GitHub-hosted runners cannot reach a local machine). One-time setup:

1. Settings → Actions → Runners → *New self-hosted runner*, install it on the host, label `copilot-host`.
2. Settings → Environments: create `staging`, and `production` with *Required reviewers* (the approval step).
3. Settings → Secrets: `COPILOT_API_KEY`. Variables: `DEPLOY_ENABLED=true`, `DEPLOY_DIR=<path of the checkout on the host>`.

Without `DEPLOY_ENABLED` the deploy jobs are skipped and CD still builds, tests and publishes.

## 6. Releasing a new version

```bash
make release VERSION=0.4.0        # annotated data-/model-/release tags (scripts/release.py)
git push origin --tags            # tag v0.4.0 -> CD builds, publishes, waits for approval, deploys prod
```

## 7. Checks after a deploy

```bash
curl -s localhost:8000/health                          # status ok, environment prod, version
curl -s localhost:8000/metrics | grep copilot_model    # served model's F1 and registry version
docker compose -p copilot-prod ps                      # all services Up
tail deploy/history-prod.log
```

Stop an environment without losing its data: `docker compose -p copilot-<env> stop`.
