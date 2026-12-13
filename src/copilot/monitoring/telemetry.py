"""Production telemetry for the API: structured logs and Prometheus metrics.

Structured logging
    Every prediction and every error is one JSON line in ``logs/predictions.jsonl``
    (``COPILOT_PREDICTION_LOG`` overrides the path), and the same record goes to the
    ``support_copilot.predictions`` logger, so ``docker compose logs api`` shows it too.
    The ticket text itself is not logged, only its length: logs must not hold customer data.

Prometheus metrics (served at ``GET /metrics``)
    request-level      copilot_requests_total, copilot_request_latency_seconds,
                       copilot_request_errors_total
    prediction-level   copilot_predictions_total{task,label}, copilot_prediction_confidence,
                       copilot_needs_review_total
    model / data state copilot_model_test_macro_f1, copilot_model_novel_macro_f1,
                       copilot_model_registry_version, copilot_data_drift_detected,
                       copilot_drift_share, copilot_drift_live_rows,
                       copilot_live_accuracy, copilot_live_reviewed_tickets
    State gauges are refreshed from reports/*.json and the ticket database at each scrape.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORTS_DIR = PROJECT_ROOT / "reports"
TASKS = ("queue", "priority")

logger = logging.getLogger("support_copilot.predictions")
if not logger.handlers:  # uvicorn configures only its own loggers: send these to stdout too
    _stdout = logging.StreamHandler()
    _stdout.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_stdout)
    logger.setLevel(logging.INFO)
    logger.propagate = False
_write_lock = threading.Lock()

# --------------------------------------------------------------------------- structured logs


def prediction_log_path() -> Path:
    return Path(os.environ.get("COPILOT_PREDICTION_LOG") or PROJECT_ROOT / "logs" / "predictions.jsonl")


def log_event(event: str, **fields: Any) -> dict[str, Any]:
    """Append one JSON record (``event`` = prediction | error) and return it."""
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
              "event": event, **fields}
    line = json.dumps(record, default=str, ensure_ascii=False)
    logger.info(line)
    path = prediction_log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _write_lock, path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:  # a read-only volume must never break a prediction
        logger.warning("could not write %s", path)
    return record


# --------------------------------------------------------------------------- metrics

REGISTRY = CollectorRegistry()

REQUESTS = Counter("copilot_requests_total", "HTTP requests", ["endpoint", "method", "status"],
                   registry=REGISTRY)
LATENCY = Histogram("copilot_request_latency_seconds", "Request latency", ["endpoint"],
                    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
                    registry=REGISTRY)
ERRORS = Counter("copilot_request_errors_total", "Requests that ended in an error",
                 ["endpoint", "status"], registry=REGISTRY)
PREDICTIONS = Counter("copilot_predictions_total", "Predictions served", ["task", "label"],
                      registry=REGISTRY)
CONFIDENCE = Histogram("copilot_prediction_confidence", "Confidence of served predictions",
                       ["task"], buckets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
                       registry=REGISTRY)
NEEDS_REVIEW = Counter("copilot_needs_review_total",
                       "Predictions below the review threshold (sent to a human)", registry=REGISTRY)

MODEL_F1 = Gauge("copilot_model_test_macro_f1", "Champion test macro F1", ["task"], registry=REGISTRY)
MODEL_NOVEL_F1 = Gauge("copilot_model_novel_macro_f1", "Champion macro F1 on novel tickets",
                       ["task"], registry=REGISTRY)
MODEL_VERSION = Gauge("copilot_model_registry_version", "MLflow registry version being served",
                      ["task"], registry=REGISTRY)
DRIFT = Gauge("copilot_data_drift_detected", "1 if the last drift report flags dataset drift",
              registry=REGISTRY)
DRIFT_SHARE = Gauge("copilot_drift_share", "Share of monitored features that drifted",
                    registry=REGISTRY)
DRIFT_ROWS = Gauge("copilot_drift_live_rows", "Live tickets in the last drift report",
                   registry=REGISTRY)
LIVE_ACCURACY = Gauge("copilot_live_accuracy",
                      "Accuracy on tickets an agent confirmed or corrected", ["task"],
                      registry=REGISTRY)
LIVE_REVIEWED = Gauge("copilot_live_reviewed_tickets", "Tickets with agent feedback",
                      registry=REGISTRY)


def record_prediction(task: str, label: str, confidence: float) -> None:
    PREDICTIONS.labels(task=task, label=label).inc()
    CONFIDENCE.labels(task=task).observe(confidence)


def _read(name: str) -> dict[str, Any]:
    path = REPORTS_DIR / name
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        return {}


def refresh_state_gauges() -> None:
    """Model, drift and live-accuracy state, read at scrape time."""
    for task in TASKS:
        metrics = _read(f"metrics_{task}.json")
        if "macro_f1" in metrics:
            MODEL_F1.labels(task=task).set(float(metrics["macro_f1"]))
        if metrics.get("novel_macro_f1") is not None:
            MODEL_NOVEL_F1.labels(task=task).set(float(metrics["novel_macro_f1"]))
        if str(metrics.get("registry_version", "")).isdigit():
            MODEL_VERSION.labels(task=task).set(int(metrics["registry_version"]))
    drift = _read("drift_report.json")
    if drift:
        DRIFT.set(1.0 if drift.get("dataset_drift") else 0.0)
        DRIFT_SHARE.set(float(drift.get("share_of_drifted_columns") or 0.0))
        DRIFT_ROWS.set(float(drift.get("n_current") or 0))
    try:
        from copilot.monitoring.live_metrics import live_accuracy

        live = live_accuracy()
    except Exception:  # the metrics page must render even without a database
        return
    LIVE_REVIEWED.set(live["n_reviewed"])
    for task in TASKS:
        value = live.get(f"{task}_accuracy")
        if value is not None:
            LIVE_ACCURACY.labels(task=task).set(value)


def metrics_payload() -> tuple[bytes, str]:
    refresh_state_gauges()
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
