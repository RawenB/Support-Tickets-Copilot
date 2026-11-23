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
