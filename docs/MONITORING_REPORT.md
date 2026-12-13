# Monitoring and performance report

What is watched in production, how, which thresholds raise an alert, and what was measured.
Figures are dated 13 Dec 2026, champion v7 for both tasks.

## 1. What is monitored, and where

| Signal | Source | Exposed as | Looked at in |
|---|---|---|---|
| Every prediction (labels, confidences, review flag, latency, text length) | `app/api.py` → `copilot/monitoring/telemetry.py` | JSON line in `logs/predictions.jsonl` + stdout | `docker compose logs api`, `jq` |
| Every error (4xx/5xx, unhandled exceptions) | API middleware | JSON line `"event": "error"` + `copilot_request_errors_total` | logs, Grafana |
| Traffic and latency | API middleware | `copilot_requests_total`, `copilot_request_latency_seconds` (histogram) | Grafana *Traffic and latency* |
| Prediction distribution and confidence | `_predict` | `copilot_predictions_total{task,label}`, `copilot_prediction_confidence`, `copilot_needs_review_total` | Grafana *Predictions* |
| Offline quality of the served model | `reports/metrics_<task>.json` | `copilot_model_test_macro_f1`, `copilot_model_novel_macro_f1`, `copilot_model_registry_version` | Grafana *Model quality* |
| **Data drift** (lengths, label mix) on live tickets vs training | Evidently (`copilot/monitoring/drift.py`, Prefect `drift-monitor`, daily) | `reports/drift_report.json` → `copilot_data_drift_detected`, `copilot_drift_share`, `copilot_drift_live_rows` | Grafana *Data drift* |
| **Prediction drift** (predicted queue / priority mix) | same Evidently report (`queue`, `priority` columns are the model's outputs on live tickets) | same | same |
| **Live accuracy** from agent feedback (confirmations + corrections) | `copilot/monitoring/live_metrics.py` | `copilot_live_accuracy{task}`, `copilot_live_reviewed_tickets` | Grafana *Model quality* |

State gauges (model, drift, live accuracy) are refreshed from the files and the ticket
database at each Prometheus scrape (every 15 s), so they never go stale.

Stack: `make deploy-prod` (or `make monitoring-up`) → Prometheus `:9090`, Grafana `:3000`
(dashboard *Support Copilot*, provisioned from `monitoring/grafana/`, 20 panels, alert list).

## 2. Alert rules (`monitoring/prometheus/alerts.yml`)

| Alert | Condition | For | Severity | Response |
|---|---|---|---|---|
| CopilotApiDown | scrape fails | 1 m | critical | `docker compose -p copilot-prod ps`, logs, `make deploy-rollback ENV=prod` |
| HighErrorRate | 5xx > 5 % of requests | 5 m | critical | error lines in the log; rollback if after a deploy |
| HighPredictionLatency | p95 `/predict` > 1 s | 5 m | warning | host load; baseline is 0.18 s |
| ManyLowConfidencePredictions | > 50 % of predictions need review | 15 m | warning | early drift signal: check the drift report, inspect reviewed tickets |
| DataDriftDetected | Evidently drift **and** ≥ 200 live tickets | — | warning | CT flow decides; retrain if new labels exist |
| LiveAccuracyDrop | live accuracy < 0.70 with ≥ 50 reviewed tickets | 10 m | critical | `make feedback-retrain` (the CT flow does it automatically) |
| ChampionBelowQualityGate | served model F1 < 0.70 or novel F1 < 0.40 | — | critical | `make rollback TASK=<task>` |

Thresholds are the same numbers as the training gates (`params.yaml`: `f1_gate`,
`promotion.novel_f1_gate`, `review_threshold`, `ct.*`), so offline and online use one definition
of "good enough". `promtool check rules` → `SUCCESS: 7 rules found`.

**Why drift needs 200 tickets.** Evidently compares distributions; on a few dozen tickets
any difference looks significant. The current report (`reports/drift_report.json`) shows it:
53 live tickets, all 4 columns flagged. The alert and the CT flow ignore it until 200 tickets
(`ct.min_drift_rows`), which avoids retraining on noise.

## 3. Retraining procedure

```mermaid
flowchart TD
  A["continuous-training flow<br/>(Prefect, daily 07:00)"] --> B{"new validated batch<br/>in data/incoming/?"}
  B -->|yes| C["ingest-new-data: validate → data/raw/batches → dvc add<br/>→ training-pipeline"]
  B -->|no| D{"≥ 50 new agent<br/>corrections?"}
  D -->|yes| E["feedback-retrain"]
  D -->|no| F{"live accuracy < 0.70<br/>or drift on ≥ 200 tickets?"}
  F -->|yes| G["alert only: degradation<br/>without new labels"]
  F -->|no| H["nothing to do"]
  C --> I["gates: F1 ≥ 0.70, novel F1 ≥ 0.40,<br/>no regression > 0.005 vs champion"]
  E --> I
  I -->|pass| J["@challenger → @champion<br/>(old one → @previous_champion)"]
  I -->|fail| K["champion kept, run marked failed"]
```

Retraining only happens when there are **new labels**: drift alone cannot fix a model, it says
the data changed but not what the right answers are. The decision of every run is written to
`reports/ct_decision.json` and is visible in the Prefect UI. Manual equivalents: `make ct`,
`make ct-dry-run`, `make ingest-new-data`, `make feedback-retrain`, `make rollback TASK=…`.

## 4. Measured performance

### 4.1 Model quality (offline, held-out test split, 3 562 tickets)

| Task | Macro F1 | Seen-like tickets | Novel tickets (31 %) | 5-fold CV macro F1 |
|---|---|---|---|---|
| queue | 0.823 | 0.959 | 0.469 | 0.775 ± 0.007 |
| priority | 0.847 | 0.971 | 0.554 | 0.793 ± 0.006 |

### 4.2 Confidence and the review threshold

500 test tickets replayed through the champions (DVC stage `simulate_stream`, injected
incidents excluded):

| | Tickets | Share | Queue accuracy | Priority accuracy |
|---|---|---|---|---|
| confident (min confidence ≥ 0.70) | 284 | 56.8 % | **0.993** | **0.989** |
| sent to review (< 0.70) | 216 | 43.2 % | 0.468 | 0.560 |

Median confidence 0.753. **Conclusion**: confidence is reliable; the 0.70 threshold lets the
copilot triage over half the tickets with ~99 % accuracy and sends the uncertain half to a
human. A normal review share is therefore ~43 %; the *ManyLowConfidencePredictions* alert fires
above 50 %. (Repeating one test ticket during the demo pushes the share to 90 %+ and makes the
alert go *pending*: that is the alert working, not a model problem.)

### 4.3 Latency

| Setting | p50 | p95 |
|---|---|---|
| In-process, real models (`tests/test_api.py`, Apple M-series) | 161 ms | 181 ms |
| Docker container on the same Mac (CPU only, no MPS in Linux VM) | — | ≈ 430 ms |
| API overhead only (stub model) | — | < 50 ms (tested) |

Most of the time is the sentence-embedding member of the ensemble. Alert threshold: 1 s.

### 4.4 Reliability checks done

* Deploy of a broken image to staging → health check failed → automatic rollback, staging kept serving.
* CD smoke test: missing key → 401; no models → clean 503, counted and logged.
* Prometheus target `copilot-api` up; 7 rules loaded and healthy; Grafana datasource healthy, dashboard provisioned.

## 5. Limits

* Live accuracy depends on agents confirming or correcting tickets; with little feedback the
  gauge shows "no feedback yet" and the alert is suppressed (≥ 50 reviewed tickets).
* Alerts are shown in Prometheus / Grafana; no e-mail or Slack receiver is configured
  (Alertmanager would be the next step).
* Single host: staging and prod run on the same Docker host, separated by compose project,
  ports and volumes.
