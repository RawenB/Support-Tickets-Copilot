"""The DVC stream replay must stay offline: sandbox DB, labelled spikes, realistic clock."""

from __future__ import annotations

import pytest

from copilot.incidents import simulate_stream as sim


def _rows(n, queue="technical_support"):
    return [{"ticket_id": f"T-{i}", "subject": "s", "body": "b", "queue": queue,
             "priority": "low", "true_queue": queue, "true_priority": "low",
             "confidence": 0.9, "created_at": "now"} for i in range(n)]


def test_timeline_injects_labelled_spikes(monkeypatch):
    monkeypatch.setattr(sim, "_load_params", lambda: {"seed": 1, "incident": {
        "eval_interval_minutes": 10,
        "eval_spikes": [{"queue": "technical_support", "count": 6}]}})
    events = sim._evaluation_timeline(_rows(20))
    spikes = [e for e in events if e["spike_id"]]
    assert len(events) == 26 and len(spikes) == 6
    assert len({e["ticket_id"] for e in events}) == 26, "spike tickets get their own ids"
    times = [e["created_at"] for e in events]
    assert times == sorted(times) and len(set(times)) > 20, "a real clock, not one instant"


def test_replay_refuses_the_product_database(monkeypatch, tmp_db):
    with pytest.raises(SystemExit, match="product database"):
        sim.main(["--sample", "1", "--sandbox-db", str(tmp_db)])
