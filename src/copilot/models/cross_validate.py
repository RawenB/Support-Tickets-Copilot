"""Stratified k-fold cross-validation of the production recipe.

    python -m copilot.models.cross_validate --task queue [--folds 5]

Why: the champion is chosen on one validation split and scored once on one test split. CV
shows how stable that score is across different train/validation partitions (mean +- std).

What is cross-validated: the pool of train + val tickets (the test split stays untouched,
so the held-out test score in reports/metrics_<task>.json remains unbiased). In each fold
every ensemble member is refit on the other folds and the champion's blend weights (read
from reports/metrics_<task>.json) are applied unchanged. Each fold reports overall macro F1
and the novel-ticket slice, so the memorisation effect of paraphrased tickets is visible.

Sentence embeddings do not depend on the fold, so they are computed once and looked up.

Outputs: reports/cv_<task>.json (DVC metric) and one MLflow run in the
"support-copilot-cv" experiment with a nested run per fold.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from sklearn.model_selection import StratifiedKFold

from copilot.models.blend import BlendedTicketModel
from copilot.models.knn import KNNTicketModel
from copilot.models.metrics import classification_metrics, novelty_scores
from copilot.models.train import _knn_member, _load_splits, _tfidf_pipeline
from copilot.utils.config import load_yaml
from copilot.utils.lineage import lineage_tags
from copilot.utils.mlflow_utils import setup_mlflow
from copilot.utils.seed import set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORTS_DIR = PROJECT_ROOT / "reports"
EXPERIMENT = "support-copilot-cv"
logger = logging.getLogger("support_copilot.models.cv")


def _champion_weights(task: str, members: list[str]) -> dict[str, float]:
    path = REPORTS_DIR / f"metrics_{task}.json"
    weights = (json.loads(path.read_text()).get("blend_weights") if path.exists() else None) or {}
    weights = {name: float(w) for name, w in weights.items() if float(w) > 0}
    return weights or {name: 1.0 / len(members) for name in members}


def _embedding_lookup(model: KNNTicketModel, texts: list[str]) -> KNNTicketModel:
    """Encode every text once; the fold models then look embeddings up instead of re-encoding."""
    vectors = model._encode(texts)
    table = {text: vectors[i] for i, text in enumerate(texts)}
    model._encode = lambda batch: np.stack([table[str(t)] for t in batch])  # type: ignore[method-assign]
    return model


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {"mean": float(array.mean()), "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
            "min": float(array.min()), "max": float(array.max())}


def cross_validate(task: str, folds: int = 5, data_path: str | None = None,
                   track: bool = True) -> dict[str, Any]:
    params = load_yaml(PROJECT_ROOT / "params.yaml")
    config = load_yaml(PROJECT_ROOT / "configs" / f"train_{task}.yaml")["train"]
    seed = int(params.get("seed", 42))
    novelty_threshold = float(params.get("eval", {}).get("novelty_threshold", 0.6))
    set_seed(seed)

    (x_train, y_train), (x_val, y_val), _ = _load_splits(data_path, task, seed)[0]
    texts = np.asarray(x_train + x_val, dtype=object)
    labels_all = np.asarray(y_train + y_val)
    labels = sorted(set(labels_all.tolist()))

    weights = _champion_weights(task, list(config.get("ensemble", {}).get("members", [])))
    members = list(weights)
    logger.info("CV %s: %d tickets, %d folds, members %s", task, len(texts), folds, weights)

    shared_embedding = None
    if "knn_embedding" in members:
        shared_embedding = _embedding_lookup(_knn_member("knn_embedding", config.get("knn", {})),
                                             texts.tolist())

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_rows: list[dict[str, Any]] = []
    for fold, (fit_idx, eval_idx) in enumerate(splitter.split(texts, labels_all), start=1):
        started = time.time()
        fit_x, eval_x = texts[fit_idx].tolist(), texts[eval_idx].tolist()
        fit_y, eval_y = labels_all[fit_idx].tolist(), labels_all[eval_idx].tolist()
        components: dict[str, Any] = {}
        for name in members:
            if name == "tfidf_sgd":
                model = _tfidf_pipeline(config.get("tfidf", {}), seed)
            elif name == "knn_embedding" and shared_embedding is not None:
                model = KNNTicketModel("embedding", k=shared_embedding.k, power=shared_embedding.power)
                model._encode = shared_embedding._encode  # type: ignore[method-assign]
            else:
                model = _knn_member(name, config.get("knn", {}))
            components[name] = model.fit(fit_x, fit_y)

        member_f1 = {}
        for name, model in components.items():
            pred = model.predict(eval_x)
            member_f1[name] = classification_metrics(eval_y, pred, labels=labels)["macro_f1"]
        ensemble = BlendedTicketModel(components, weights, labels)
        novel = novelty_scores(fit_x, eval_x) < novelty_threshold
        metrics = classification_metrics(eval_y, ensemble.predict(eval_x), labels=labels, novel_mask=novel)
        row = {"fold": fold, "n_fit": len(fit_x), "n_eval": len(eval_x),
               "seconds": round(time.time() - started, 1), **metrics,
               **{f"member_macro_f1.{k}": v for k, v in member_f1.items()}}
        fold_rows.append(row)
        logger.info("fold %d/%d: macro F1 %.4f, novel %.4f (%.0fs)", fold, folds, metrics["macro_f1"],
                    metrics.get("novel_macro_f1", float("nan")), row["seconds"])

    keys = ["macro_f1", "accuracy", "weighted_f1", "novel_macro_f1", "seen_macro_f1", "novel_share"]
    keys += [k for k in fold_rows[0] if k.startswith("member_macro_f1.")]
    summary = {k: _summary([r[k] for r in fold_rows if k in r]) for k in keys if k in fold_rows[0]}
    held_out = {}
    metrics_path = REPORTS_DIR / f"metrics_{task}.json"
    if metrics_path.exists():
        current = json.loads(metrics_path.read_text())
        held_out = {k: current.get(k) for k in ("macro_f1", "novel_macro_f1", "val_macro_f1")}

    report = {"task": task, "folds": folds, "seed": seed, "pool": "train+val", "n_tickets": len(texts),
              "blend_weights": weights, "novelty_threshold": novelty_threshold,
              "macro_f1_mean": summary["macro_f1"]["mean"], "macro_f1_std": summary["macro_f1"]["std"],
              "novel_macro_f1_mean": summary.get("novel_macro_f1", {}).get("mean"),
              "novel_macro_f1_std": summary.get("novel_macro_f1", {}).get("std"),
              "summary": summary, "held_out_test": held_out, "per_fold": fold_rows}

    if track:
        setup_mlflow(EXPERIMENT)
        with mlflow.start_run(run_name=f"cv-{task}-{folds}fold"):
            mlflow.set_tags({**lineage_tags(), "task": task, "kind": "cross-validation"})
            mlflow.log_params({"task": task, "folds": folds, "seed": seed, "pool": "train+val",
                               **{f"blend_weight.{k}": v for k, v in weights.items()}})
            for row in fold_rows:
                with mlflow.start_run(run_name=f"fold-{row['fold']}", nested=True):
                    mlflow.log_metrics({k: v for k, v in row.items()
                                        if isinstance(v, (int, float)) and k != "fold"})
            mlflow.log_metrics({f"cv_{k}_{stat}": v for k, s in summary.items() for stat, v in s.items()})
            mlflow.log_dict(report, f"cv_{task}.json")
            report["mlflow_run_id"] = mlflow.active_run().info.run_id
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Stratified k-fold CV of the production recipe")
    parser.add_argument("--task", choices=["queue", "priority"], required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    args = parser.parse_args()
    report = cross_validate(args.task, folds=args.folds, track=not args.no_track)
    REPORTS_DIR.mkdir(exist_ok=True)
    out = REPORTS_DIR / f"cv_{args.task}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    s = report["summary"]
    print(f"{args.task}: macro F1 {s['macro_f1']['mean']:.4f} +- {s['macro_f1']['std']:.4f}"
          + (f", novel {s['novel_macro_f1']['mean']:.4f} +- {s['novel_macro_f1']['std']:.4f}"
             if "novel_macro_f1" in s else "")
          + f" over {args.folds} folds -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
