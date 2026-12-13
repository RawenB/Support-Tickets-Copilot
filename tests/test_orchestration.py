"""Decision logic of the Prefect flows, with the heavy tasks (DVC, MLflow, models) faked."""

from __future__ import annotations

import pytest

flows = pytest.importorskip("copilot.orchestration.flows")


@pytest.fixture(autouse=True, scope="module")
def prefect_backend():
    """Throwaway Prefect API + database, shut down before pytest closes its streams."""
    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness():
        yield


@pytest.fixture()
def fake_tasks(tmp_path, monkeypatch):
    calls: dict[str, list] = {"repro": [], "promote": [], "reclassify": [], "drift": []}
    state = {"gate": True, "registry": {"champion": "7", "challenger": "7"}, "promoted": True,
             "drift": {"dataset_drift": False, "n_current": 0}}

    monkeypatch.setattr(flows, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(flows, "RUN_SUMMARY", tmp_path / "pipeline_run.json")
    monkeypatch.setattr(flows, "dvc_pull", lambda: True)
    monkeypatch.setattr(flows, "dvc_repro", lambda target: calls["repro"].append(target)
                        or {"target": target, "status": "up_to_date", "seconds": 0.0})
    monkeypatch.setattr(flows, "quality_gate", lambda: {
        "passed": state["gate"],
        "report": "Model gate passed." if state["gate"] else "MODEL GATE FAILED:\n- queue: low"})
    monkeypatch.setattr(flows, "registry_state", lambda name: {"model": name, **state["registry"]})

    def _promote(name):
        calls["promote"].append(name)
        return {"task": name, "version": state["registry"]["challenger"],
                "promoted": state["promoted"], "reasons": [], "macro_f1": 0.8, "novel_macro_f1": 0.5}

    monkeypatch.setattr(flows, "promote", _promote)
    monkeypatch.setattr(flows, "reclassify_open_tickets",
                        lambda: calls["reclassify"].append(1) or {"rescored": 0})
    monkeypatch.setattr(flows, "drift_check", lambda: calls["drift"].append(1) or dict(state["drift"]))
    return calls, state


def test_pipeline_runs_every_stage_in_order(fake_tasks):
    calls, _ = fake_tasks
    flows.training_pipeline(pull=False)
    assert calls["repro"] == ["validate", "train@queue", "train@priority", "evaluate",
                              "rag_eval", "incident_eval"]
    assert calls["drift"] == [1]


def test_no_new_challenger_means_no_promotion(fake_tasks):
    calls, _ = fake_tasks
    summary = flows.training_pipeline(pull=False)
    assert calls["promote"] == [], "re-promoting the champion would overwrite its decision record"
    assert {p["skipped"] for p in summary["promotions"]} == {"no new challenger"}
    assert calls["reclassify"] == []


def test_new_challenger_is_promoted_and_tickets_rescored(fake_tasks):
    calls, state = fake_tasks
    state["registry"] = {"champion": "7", "challenger": "8"}
    flows.training_pipeline(pull=False)
    assert calls["promote"] == ["queue", "priority"]
    assert calls["reclassify"] == [1]


def test_rejected_challenger_does_not_rescore(fake_tasks):
    calls, state = fake_tasks
    state["registry"] = {"champion": "7", "challenger": "8"}
    state["promoted"] = False
    flows.training_pipeline(pull=False)
    assert calls["promote"] == ["queue", "priority"]
    assert calls["reclassify"] == []


def test_failed_gate_blocks_promotion_and_fails_the_run(fake_tasks):
    calls, state = fake_tasks
    state["gate"] = False
    state["registry"] = {"champion": "7", "challenger": "8"}
    run = flows.training_pipeline(pull=False, return_state=True)
    assert run.is_failed()
    assert calls["promote"] == []
    assert (flows.RUN_SUMMARY).exists(), "the summary is written even when the gate fails"


def test_drift_on_a_small_sample_is_recorded_without_action(fake_tasks):
    _, state = fake_tasks
    state["drift"] = {"dataset_drift": True, "n_current": 52, "share_of_drifted_columns": 1.0}
    report = flows.drift_monitor(auto_retrain=True, min_current_rows=200)
    assert report["action"] == "none" and report["sample_large_enough"] is False


def test_drift_on_a_large_sample_alerts(fake_tasks):
    calls, state = fake_tasks
    state["drift"] = {"dataset_drift": True, "n_current": 900, "share_of_drifted_columns": 0.75}
    report = flows.drift_monitor(auto_retrain=False)
    assert report["action"] == "alert"
    assert calls["repro"] == [], "alert only: retraining is not started without auto_retrain"


# --------------------------------------------------------------------------- new data + CT

GOOD_BATCH = "subject,body,queue,priority,language\nVPN down,Cannot connect since 9am,it_support,high,en\n"


@pytest.fixture()
def data_dirs(tmp_path, monkeypatch, fake_tasks):
    calls, state = fake_tasks
    incoming, batches = tmp_path / "incoming", tmp_path / "batches"
    incoming.mkdir()
    monkeypatch.setattr(flows, "INCOMING_DIR", incoming)
    monkeypatch.setattr(flows, "BATCHES_DIR", batches)
    monkeypatch.setattr(flows, "CT_STATE", tmp_path / "ct_state.json")
    monkeypatch.setattr(flows, "CT_DECISION", tmp_path / "ct_decision.json")
    monkeypatch.setattr(flows, "_dvc", lambda *args, **kw: calls.setdefault("dvc", []).append(args))
    trained = []
    monkeypatch.setattr(flows, "training_pipeline", lambda **kw: trained.append(kw) or {"ok": True})
    return incoming, batches, calls, trained


def test_ingest_accepts_valid_and_rejects_invalid_batches(data_dirs):
    incoming, batches, calls, trained = data_dirs
    (incoming / "good.csv").write_text(GOOD_BATCH)
    (incoming / "bad.csv").write_text("subject,body\nhello,world\n")
    summary = flows.ingest_new_data()
    assert [r["file"] for r in summary["accepted"]] == ["good.csv"]
    assert "missing columns" in summary["rejected"][0]["problems"][0]
    assert len(list(batches.glob("*_good.csv"))) == 1
    assert (incoming / "rejected" / "bad.csv.reasons.json").exists()
    assert calls["dvc"] == [("add", "data/raw/batches")], "accepted data is versioned"
    assert len(trained) == 1, "new data starts a training run"


def test_ingest_with_nothing_new_does_nothing(data_dirs):
    _, _, calls, trained = data_dirs
    assert flows.ingest_new_data()["accepted"] == [] and trained == [] and "dvc" not in calls


def test_ct_routes_new_data_to_ingestion(data_dirs, monkeypatch):
    incoming, _, _, trained = data_dirs
    (incoming / "good.csv").write_text(GOOD_BATCH)
    decision = flows.continuous_training()
    assert decision["triggers"]["new_data"] and decision["action"] == "ingest-new-data"
    assert len(trained) == 1


def test_ct_drift_without_new_labels_only_alerts(data_dirs, monkeypatch):
    _, _, _, trained = data_dirs
    monkeypatch.setattr(flows, "drift_check",
                        lambda: {"dataset_drift": True, "n_current": 500, "share_of_drifted_columns": 1.0})
    monkeypatch.setattr(flows, "_new_corrections_since", lambda since: 0)
    decision = flows.continuous_training()
    assert decision["triggers"]["drift"] and decision["action"].startswith("alert")
    assert trained == []


def test_ct_enough_corrections_trigger_feedback_retrain(data_dirs, monkeypatch):
    monkeypatch.setattr(flows, "_new_corrections_since", lambda since: 80)
    ran = []
    monkeypatch.setattr(flows, "feedback_retrain_flow", lambda **kw: ran.append(1) or {"tasks": {}})
    decision = flows.continuous_training()
    assert decision["action"] == "feedback-retrain" and ran == [1]
