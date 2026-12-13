"""Cross-validation of the production recipe (copilot.models.cross_validate)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from copilot.models import cross_validate as cv


def _synthetic(path: Path) -> Path:
    billing = ["invoice charged twice", "refund for my payment", "billing error on card",
               "wrong amount on invoice", "payment refund request"]
    technical = ["cannot log in to account", "password reset fails", "app crashes on start",
                 "login page error", "server not responding"]
    rows = []
    for i in range(30):
        rows.append({"subject": billing[i % 5], "body": f"{billing[i % 5]} order {i}",
                     "queue": "billing", "priority": "medium", "language": "en"})
        rows.append({"subject": technical[i % 5], "body": f"{technical[i % 5]} device {i}",
                     "queue": "technical", "priority": "high", "language": "en"})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_cross_validation_reports_every_fold_and_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "_champion_weights", lambda task, members: {"knn_char": 0.5, "knn_word": 0.5})
    report = cv.cross_validate("queue", folds=3, data_path=str(_synthetic(tmp_path / "t.csv")), track=False)

    assert report["folds"] == 3 and len(report["per_fold"]) == 3
    assert report["pool"] == "train+val"
    # the test split is never part of the CV pool
    assert report["n_tickets"] == sum(r["n_eval"] for r in report["per_fold"]) < 60
    for row in report["per_fold"]:
        assert 0.0 <= row["macro_f1"] <= 1.0
        assert {"member_macro_f1.knn_char", "member_macro_f1.knn_word"} <= set(row)
    assert report["summary"]["macro_f1"]["std"] >= 0.0
    assert report["macro_f1_mean"] > 0.8  # two clearly separable queues


def test_champion_weights_fall_back_to_uniform(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "REPORTS_DIR", tmp_path)
    assert cv._champion_weights("queue", ["knn_char", "knn_word"]) == {"knn_char": 0.5, "knn_word": 0.5}
