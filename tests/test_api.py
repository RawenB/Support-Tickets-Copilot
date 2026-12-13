"""REST API: intake, predictions, API-key protection."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import api as api_module
from copilot.db import repository as repo

LABELS = {"queue": ("billing_and_payments", 0.93), "priority": ("high", 0.81)}


@pytest.fixture()
def client(monkeypatch):
    def fake_predict(text, *, task="queue", model_path=None):
        label, confidence = LABELS[task]
        return {"task": task, "label": label, "confidence": confidence, "model_path": "fake"}

    monkeypatch.setattr(api_module.predict_module, "predict", fake_predict)
    monkeypatch.delenv("COPILOT_API_KEY", raising=False)
    monkeypatch.setenv("COPILOT_SKIP_WARMUP", "1")
    return TestClient(api_module.api)


def test_health_reports_auth_mode(client):
    body = client.get("/health").json()
    assert body["auth"].startswith("disabled") and "models_loaded" in body


def test_predict_returns_labels_and_review_flag(client):
    body = client.post("/predict", json={"subject": "Invoice", "body": "Charged twice"}).json()
    assert body["queue"] == "billing_and_payments" and body["priority"] == "high"
    assert body["needs_review"] is False


def test_create_ticket_stores_it_and_drafts_a_reply(client):
    response = client.post("/tickets", json={
        "subject": "Invoice charged twice", "body": "My card was billed two times for March.",
        "customer_name": "Sam", "customer_email": "sam@example.com"})
    assert response.status_code == 201, response.text
    body = response.json()
    stored = next(t for t in repo.list_tickets() if t["ticket_id"] == body["ticket_id"])
    assert stored["queue"] == "billing_and_payments" and stored["customer_email"] == "sam@example.com"
    assert client.get(f"/tickets/{body['ticket_id']}").json()["ticket_id"] == body["ticket_id"]


def test_validation_and_missing_ticket(client):
    assert client.post("/tickets", json={"body": "x", "customer_email": "not-an-email"}).status_code == 422
    assert client.post("/predict", json={"subject": "only subject"}).status_code == 422
    assert client.get("/tickets/NOPE").status_code == 404


def test_api_key_is_enforced_when_configured(client, monkeypatch):
    monkeypatch.setenv("COPILOT_API_KEY", "s3cret")
    payload = {"subject": "a", "body": "b"}
    assert client.post("/predict", json=payload).status_code == 401
    assert client.post("/predict", json=payload, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/predict", json=payload, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200


# --------------------------------------------------------------------------- monitoring

def _log_records(path):
    import json

    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_prediction_is_logged_as_structured_json_without_the_text(client, tmp_prediction_log):
    response = client.post("/predict", json={"subject": "Invoice", "body": "Charged twice"})
    records = [r for r in _log_records(tmp_prediction_log) if r["event"] == "prediction"]
    assert len(records) == 1
    record = records[0]
    assert record["queue"] == "billing_and_payments" and record["priority"] == "high"
    assert record["request_id"] == response.headers["X-Request-ID"]
    assert record["latency_ms"] >= 0 and record["text_chars"] > 0
    assert "Charged twice" not in tmp_prediction_log.read_text(), "customer text must not be logged"


def test_errors_are_logged_and_counted(client, tmp_prediction_log):
    from copilot.monitoring import telemetry

    before = telemetry.ERRORS.labels(endpoint="/predict", status="422")._value.get()
    assert client.post("/predict", json={"subject": "no body"}).status_code == 422
    assert telemetry.ERRORS.labels(endpoint="/predict", status="422")._value.get() == before + 1
    errors = [r for r in _log_records(tmp_prediction_log) if r["event"] == "error"]
    assert errors and errors[-1]["status"] == 422 and errors[-1]["endpoint"] == "/predict"


def test_metrics_endpoint_exposes_prometheus_metrics(client):
    client.post("/predict", json={"subject": "Invoice", "body": "Charged twice"})
    response = client.get("/metrics")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/plain")
    text = response.text
    for name in ("copilot_requests_total", "copilot_request_latency_seconds_bucket",
                 "copilot_predictions_total", "copilot_prediction_confidence_bucket",
                 "copilot_needs_review_total"):
        assert name in text, name
    assert 'copilot_predictions_total{label="billing_and_payments",task="queue"}' in text


def test_metrics_expose_model_and_drift_state(client):
    text = client.get("/metrics").text
    assert 'copilot_model_test_macro_f1{task="queue"}' in text  # from reports/metrics_queue.json
    assert "copilot_data_drift_detected" in text


def test_predict_latency_budget(client):
    """API overhead (validation, logging, metrics) with the model call faked: p95 < 50 ms."""
    import time

    timings = []
    for _ in range(30):
        started = time.perf_counter()
        assert client.post("/predict", json={"subject": "Invoice", "body": "Charged twice"}).status_code == 200
        timings.append(time.perf_counter() - started)
    timings.sort()
    assert timings[int(0.95 * len(timings)) - 1] < 0.05


def test_live_accuracy_from_agent_feedback(make_ticket):
    from app.services.ticket_service import log_ticket_decision
    from copilot.db.repository import add_correction
    from copilot.monitoring.live_metrics import live_accuracy

    for ticket_id in ("T-1", "T-2", "T-3", "T-4"):
        make_ticket(ticket_id)
    log_ticket_decision("T-1", action="confirmed", agent="a")
    log_ticket_decision("T-2", action="confirmed", agent="a")
    add_correction(ticket_id="T-3", predicted_queue="it_support", final_queue="billing_and_payments",
                   predicted_priority="high", final_priority="high", team="Billing")
    add_correction(ticket_id="T-4", predicted_queue="it_support", final_queue="it_support",
                   predicted_priority="high", final_priority="low", team="IT")
    live = live_accuracy()
    assert live["n_reviewed"] == 4 and live["n_corrected"] == 2
    assert live["queue_accuracy"] == 0.75 and live["priority_accuracy"] == 0.75


def test_real_model_latency(monkeypatch):
    """End-to-end /predict latency with the real champion models: p95 < 1 s."""
    import time
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    if not (root / "models" / "queue_model").exists() or not any((root / "models" / "queue_model").iterdir()):
        pytest.skip("champion models not available (run `dvc pull`)")
    monkeypatch.delenv("COPILOT_API_KEY", raising=False)
    with TestClient(api_module.api) as real_client:  # runs the startup warm-up
        timings = []
        for i in range(20):
            started = time.perf_counter()
            response = real_client.post("/predict", json={
                "subject": f"Cannot log in ({i})", "body": "Password reset link expired, please help."})
            timings.append(time.perf_counter() - started)
            assert response.status_code == 200
    timings.sort()
    p95 = timings[int(0.95 * len(timings)) - 1]
    print(f"p50={timings[len(timings) // 2]*1000:.0f} ms  p95={p95*1000:.0f} ms")
    assert p95 < 1.0
