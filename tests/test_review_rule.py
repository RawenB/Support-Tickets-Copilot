"""Unfamiliar tickets go to human review even when the model is confident."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from copilot.db import repository as repo
from copilot.models.novelty import NoveltyScorer
from copilot.models.predict import predict
from copilot.models.train import train
from copilot.routing.review import needs_review, review_reasons
from copilot.routing.router import route_ticket


def test_review_reasons_combine_confidence_and_familiarity():
    rules = {"confidence_min": 0.7, "similarity_min": 0.6}
    assert review_reasons(0.95, 0.9, **rules) == []
    assert review_reasons(0.5, 0.9, **rules) == ["low_confidence"]
    assert review_reasons(0.95, 0.3, **rules) == ["unfamiliar"]
    assert review_reasons(0.5, 0.3, **rules) == ["low_confidence", "unfamiliar"]
    # tickets scored by an older model have no similarity: only confidence decides
    assert needs_review(0.95, None, **rules) is False


def test_router_sends_confident_but_unfamiliar_ticket_to_review():
    ticket = {"ticket_id": "t1", "queue": "billing_and_payments", "priority": "high"}
    familiar = route_ticket(ticket, confidence=0.92, similarity=0.85, similarity_threshold=0.6)
    unfamiliar = route_ticket(ticket, confidence=0.92, similarity=0.35, similarity_threshold=0.6)
    assert familiar["require_human_review"] is False and familiar["queue"] == "billing_and_payments"
    assert unfamiliar["require_human_review"] is True and unfamiliar["queue"] == "manual_review"
    assert unfamiliar["review_reasons"] == ["unfamiliar"]


def test_novelty_scorer_matches_seen_and_new_text():
    scorer = NoveltyScorer().fit(["vpn connection drops every hour", "invoice charged twice"] * 2)
    seen, new = scorer.similarity(["vpn connection drops every hour", "the printer is jammed"])
    assert seen == pytest.approx(1.0)
    assert new == 0.0


def _toy_tickets(path: Path) -> Path:
    technical = ["cannot login to the portal", "vpn keeps disconnecting", "password reset fails",
                 "app crashes on start", "server error when saving", "cannot access my account"]
    billing = ["invoice charged twice", "refund for my last order", "wrong amount on bill",
               "payment card declined", "need a copy of invoice", "subscription price changed"]
    rows = [{"subject": s, "body": f"{s} since yesterday please help", "queue": q, "priority": p,
             "language": "en"}
            for _ in range(3)
            for texts, q, p in ((technical, "technical", "high"), (billing, "billing", "medium"))
            for s in texts]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_trained_model_reports_similarity(tmp_path: Path):
    result = train(data_path=_toy_tickets(tmp_path / "toy.csv"), output_dir=tmp_path / "m", task="queue")
    seen, new = predict(["vpn keeps disconnecting since yesterday please help", "zebra xylophone quartz"],
                        task="queue", model_path=result["model_path"])
    assert seen["similarity"] > 0.6
    assert new["similarity"] == 0.0


@pytest.fixture()
def api_client(monkeypatch):
    from app import api as api_module

    def fake_predict(text, *, task="queue", model_path=None):
        label = "billing_and_payments" if task == "queue" else "high"
        return {"task": task, "label": label, "confidence": 0.95, "similarity": 0.2, "model_path": "fake"}

    monkeypatch.setattr(api_module.predict_module, "predict", fake_predict)
    monkeypatch.delenv("COPILOT_API_KEY", raising=False)
    monkeypatch.setenv("COPILOT_SKIP_WARMUP", "1")
    return TestClient(api_module.api)


def test_api_flags_unfamiliar_ticket_and_stores_similarity(api_client):
    body = api_client.post("/predict", json={"subject": "x", "body": "something new"}).json()
    assert body["needs_review"] is True and body["review_reasons"] == ["unfamiliar"]
    created = api_client.post("/tickets", json={"subject": "x", "body": "something new",
                                                "customer_email": "a@example.com"}).json()
    stored = next(t for t in repo.list_tickets() if t["ticket_id"] == created["ticket_id"])
    assert stored["similarity"] == pytest.approx(0.2)
    assert api_client.get(f"/tickets/{created['ticket_id']}").json()["prediction"]["needs_review"] is True


def test_repository_review_filter_includes_unfamiliar_tickets(make_ticket):
    make_ticket("confident-familiar", confidence=0.95, similarity=0.9)
    make_ticket("confident-unfamiliar", confidence=0.95, similarity=0.2)
    make_ticket("unsure", confidence=0.4, similarity=0.9)
    make_ticket("old-row", confidence=0.95)  # scored before similarity existed
    ids = {t["ticket_id"] for t in repo.list_tickets(needs_review=True)}
    assert ids == {"confident-unfamiliar", "unsure"}
    assert repo.get_dashboard_metrics()["needs_review"] == 2


def test_older_database_gets_similarity_column(tmp_db):
    with sqlite3.connect(tmp_db) as connection:
        connection.execute("ALTER TABLE tickets DROP COLUMN similarity")
    repo.initialize_database()
    with sqlite3.connect(tmp_db) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(tickets)")}
    assert "similarity" in columns
