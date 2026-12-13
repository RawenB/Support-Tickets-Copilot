# Running Support Copilot

## 1. First run (local)

```bash
source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
dvc pull                                   # data, models, FAQ index
python -m copilot.auth add --email you@example.com --name "Your Name" --role admin
make app                                   # http://localhost:8501, sign in with that account
```

`make demo` starts the app with a labelled demo administrator and no sign-in, for
presentations only.

## 2. Accounts and roles

| Role | Can do |
|---|---|
| `agent` | Inbox, Needs review, Incidents, My activity |
| `admin` | everything an agent can, plus Models & versions, Data & drift, Pipeline |

```bash
python -m copilot.auth add --email agent@example.com --name "Agent" --role agent
python -m copilot.auth list
python -m copilot.auth passwd --email agent@example.com
python -m copilot.auth disable --email agent@example.com
```

Passwords are stored as salted PBKDF2-SHA256 hashes (240,000 iterations). After 5 failed
sign-ins, the session is locked for 60 seconds. Every action in the inbox is logged under
the signed-in agent's email.

## 3. Replies to customers

"Send reply" delivers the reply through SMTP when `SMTP_HOST` is set (see `.env.example`).
Without SMTP the reply is stored in the **outbox** and the agent is told so. If the SMTP
server refuses a reply, the ticket stays open and the reply is kept for a retry.

```bash
python -m copilot.delivery list     # outbox
python -m copilot.delivery flush    # send queued/failed replies once SMTP is configured
```

## 4. REST API (ticket intake)

```bash
export COPILOT_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
make api                            # http://127.0.0.1:8000/docs
curl -X POST localhost:8000/tickets -H "X-API-Key: $COPILOT_API_KEY" \
     -H "Content-Type: application/json" \
     -d '{"subject":"Invoice charged twice","body":"I was billed twice.","customer_email":"sam@example.com"}'
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | model and auth status |
| `POST /predict` | queue + priority + needs-review flag, nothing stored |
| `POST /tickets` | classify, store, and draft a grounded reply; the ticket appears in the inbox |
| `GET /tickets/{id}` | ticket, predictions and draft |

Without `COPILOT_API_KEY` the API runs in local development mode (no key, reported by
`/health`). The Docker image refuses to start the API without a key.

## 5. Docker

```bash
dvc pull                                   # the image does not contain models or data
echo "COPILOT_API_KEY=<long random string>" >> .env
docker compose up --build                  # app :8501, api :8000
docker compose run --rm app python -m copilot.auth add --email you@example.com --role admin
```

Models, the FAQ index and reports are mounted read-only; the ticket database lives in the
`copilot-db` volume shared by the app and the API.

MLOps services (profile `mlops`):

```bash
docker compose --profile mlops up -d --build   # + MLflow :5001, Prefect :4200, scheduler
docker compose --profile mlops run --rm pipeline              # one training-pipeline run
docker compose --profile mlops run --rm pipeline drift        # one drift check
```

Monitoring (profile `monitoring`): `make monitoring-up` → Prometheus :9090, Grafana :3000
(dashboard *Support Copilot*; anonymous viewers, admin password `GRAFANA_ADMIN_PASSWORD`, default
`admin`). Structured prediction / error logs: `docker compose logs api`, or the
`copilot-logs` volume (`/srv/logs/predictions.jsonl`).

### Staging and production

```bash
make deploy-staging            # app :18501, api :18000 (compose project copilot-staging)
make deploy-prod               # app :8501, api :8000, Prometheus, Grafana (copilot-prod)
make deploy-rollback ENV=prod  # previous image
docker compose -p copilot-prod stop   # stop without losing data (never `down -v`)
```

Details, CD and the self-hosted runner setup: `docs/DEPLOYMENT.md`.

## 6. After promoting a new model

```bash
make promote TASK=queue && make promote TASK=priority
make reclassify      # re-score open tickets; resolved or corrected tickets are not touched
make drift           # refresh the drift report
```
