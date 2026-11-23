"""Re-scoring open tickets after a promotion never overwrites human decisions."""
from __future__ import annotations

from copilot.db import repository as repo
from copilot.models import reclassify as module


def test_reclassify_updates_only_open_uncorrected_tickets(make_ticket, monkeypatch):
    make_ticket("OPEN-1", queue="general", priority="low", status="new")
    make_ticket("DONE-1", queue="general", priority="low", status="resolved")
    make_ticket("FIXED-1", queue="general", priority="low", status="new")
    with repo._connect() as conn:
        conn.execute(
            "INSERT INTO corrections (ticket_id, predicted_queue, final_queue, agent, created_at)"
            " VALUES ('FIXED-1', 'general', 'billing_and_payments', 'a@example.com', '2026-11-01T00:00:00+00:00')"
        )

    def fake_predict(texts, *, task="queue", model_path=None):
        label = "technical_support" if task == "queue" else "high"
        return [{"label": label, "confidence": 0.9} for _ in texts]

    monkeypatch.setattr(module, "predict", fake_predict)
    result = module.reclassify()
    assert [c["ticket_id"] for c in result["changes"]] == ["OPEN-1"]
    tickets = {t["ticket_id"]: t for t in repo.list_tickets()}
    assert tickets["OPEN-1"]["queue"] == "technical_support" and tickets["OPEN-1"]["priority"] == "high"
    assert tickets["DONE-1"]["queue"] == "general" and tickets["FIXED-1"]["queue"] == "general"
