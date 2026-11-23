from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from copilot.incidents.simulate_stream import create_spike_cluster, insert_ticket_event


def test_simulator_inserts_ticket_event() -> None:
    record = insert_ticket_event(
        ticket_id="sim-001",
        subject="Password reset loop",
        body="I cannot sign in after reset.",
        queue="technical",
        priority="high",
        customer_email="user@example.com",
        language="en",
    )
    assert record["ticket_id"] == "sim-001"
    assert record["queue"] == "technical"
    assert record["created_at"]


ROOT = Path(__file__).resolve().parents[1]
REAL_TICKETS = [ROOT / "data" / "splits" / "test.csv", ROOT / "data" / "raw" / "customer-support-tickets.csv"]


@pytest.mark.skipif(
    not any(path.exists() for path in REAL_TICKETS),
    reason="real tickets not present: run `dvc pull`",
)
def test_spike_injection_creates_cluster() -> None:
    cluster = create_spike_cluster(
        start_time=datetime.utcnow() - timedelta(minutes=3),
        count=5,
        queue="technical_support",
    )
    assert len(cluster) == 5
    assert all(item["queue"] == "technical_support" for item in cluster)


def test_blank_subject_is_not_shown_as_nan(tmp_path, monkeypatch):
    import pandas as pd

    from copilot.incidents import simulate_stream as sim

    splits = tmp_path / "data" / "splits"
    splits.mkdir(parents=True)
    pd.DataFrame({"subject": ["", "VPN down"], "body": ["My invoice is wrong.", "Nobody can connect."],
                  "queue": ["billing_and_payments", "it_support"], "priority": ["low", "high"],
                  "language": ["en", "en"]}).to_csv(splits / "test.csv", index=False)
    monkeypatch.setattr(sim, "PROJECT_ROOT", tmp_path)
    records = sim._english_records()
    assert records[0]["subject"] == "My invoice is wrong."
    assert all(r["ticket_id"].startswith("TST-") for r in records)
