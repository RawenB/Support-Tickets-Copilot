"""Prefect flows for the Support Copilot ML lifecycle.

Three flows, each runnable from the command line or on a schedule (``copilot.orchestration.serve``):

``training-pipeline``
    dvc pull -> data stages + 27 validation checks -> train queue -> train priority -> evaluate
    -> RAG + incident evaluation -> quality gate -> promote each new @challenger that passes
    -> re-score open tickets -> drift report -> (optional) dvc push.

    DVC decides what is stale: if no code, data or parameter changed, the stages are skipped
    in seconds and no new challenger exists, so nothing is promoted.

``drift-monitor``
    Compares live tickets (SQLite) with the training split. Drift on a large enough sample
    raises an alert and, when ``auto_retrain`` is on, starts ``training-pipeline``.

``feedback-retrain``
    Retrains on human corrections from the inbox, then sends each result through the same
    promotion gates.

Examples::

    python -m copilot.orchestration.flows training                 # full lifecycle
    python -m copilot.orchestration.flows training --no-promote    # train + gate only
    python -m copilot.orchestration.flows drift --auto-retrain
    python -m copilot.orchestration.flows feedback --task queue
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact
from prefect.cache_policies import NO_CACHE

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORTS_DIR = PROJECT_ROOT / "reports"
RUN_SUMMARY = REPORTS_DIR / "pipeline_run.json"
TASKS = ("queue", "priority")


class GateFailed(RuntimeError):
    """The champion metrics do not clear the quality gates in params.yaml."""


# --------------------------------------------------------------------------- helpers


def _run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    """Run a command in the project root and stream its output to the Prefect log."""
    logger = get_run_logger()
    logger.info("$ %s", " ".join(command))
    result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True)
    for line in (result.stdout + result.stderr).strip().splitlines()[-40:]:
        logger.info("  %s", line)
    if check and result.returncode != 0:
        raise RuntimeError(f"`{' '.join(command)}` exited with {result.returncode}")
    return result


def _dvc(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return _run([sys.executable, "-m", "dvc", *args], check=check)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# --------------------------------------------------------------------------- tasks


@task(name="dvc-pull", retries=2, retry_delay_seconds=30, cache_policy=NO_CACHE)
def dvc_pull() -> bool:
    """Fetch data and model artifacts from the DVC remote. A missing remote is not fatal:
    the stages that need missing inputs are rebuilt by `dvc repro`."""
    ok = _dvc("pull", check=False).returncode == 0
    if not ok:
        get_run_logger().warning("dvc pull failed; continuing with the local cache")
    return ok


@task(name="dvc-stage", retries=1, retry_delay_seconds=10, cache_policy=NO_CACHE,
      task_run_name="dvc repro {target}")
def dvc_repro(target: str) -> dict[str, Any]:
    """Reproduce one DVC stage (and anything upstream of it that is stale)."""
    started = datetime.now(timezone.utc)
    result = _dvc("repro", target)
    ran = "Running stage" in (result.stdout + result.stderr)
    return {
        "target": target,
        "status": "ran" if ran else "up_to_date",
        "seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 1),
    }


@task(name="quality-gate", cache_policy=NO_CACHE)
def quality_gate() -> dict[str, Any]:
    """Absolute gates on the committed metrics (same script as CI's Model gate workflow)."""
    result = _run([sys.executable, "scripts/check_model_gate.py"], check=False)
    return {"passed": result.returncode == 0, "report": result.stdout.strip()}


@task(name="registry-state", cache_policy=NO_CACHE)
def registry_state(task_name: str) -> dict[str, Any]:
    """Which registry versions hold @champion and @challenger for a task."""
    from copilot.utils.mlflow_utils import setup_mlflow

    client = setup_mlflow(f"support-copilot-{task_name}")
    name = f"support-copilot-{task_name}"
    state: dict[str, Any] = {"model": name}
    for alias in ("champion", "challenger", "previous_champion"):
        try:
            state[alias] = str(client.get_model_version_by_alias(name, alias).version)
        except Exception:
            state[alias] = None
    return state


@task(name="promote", cache_policy=NO_CACHE, task_run_name="promote {task_name}")
def promote(task_name: str) -> dict[str, Any]:
    """Champion/challenger promotion with the gates and regression check in params.yaml."""
    from copilot.registry.promote import promote_model

    decision = promote_model(task_name)
    logger = get_run_logger()
    if decision["promoted"]:
        logger.info("%s: v%s promoted to @champion", task_name, decision["version"])
    else:
        logger.warning("%s: v%s rejected: %s", task_name, decision["version"],
                       "; ".join(decision["reasons"]))
    return {k: decision[k] for k in ("task", "version", "promoted", "reasons", "macro_f1",
                                      "novel_macro_f1")}


@task(name="reclassify-open-tickets", retries=1, retry_delay_seconds=10, cache_policy=NO_CACHE)
def reclassify_open_tickets() -> dict[str, Any]:
    from copilot.models.reclassify import reclassify

    return reclassify()


@task(name="drift-check", cache_policy=NO_CACHE)
def drift_check() -> dict[str, Any]:
    from copilot.monitoring.drift import check_drift

    report = check_drift()
    return {k: report.get(k) for k in ("dataset_drift", "share_of_drifted_columns",
                                       "n_reference", "n_current", "method")}


@task(name="feedback-retrain", cache_policy=NO_CACHE, task_run_name="retrain {task_name}")
def feedback_retrain(task_name: str) -> dict[str, Any]:
    from copilot.models.retrain import retrain_from_feedback

    return retrain_from_feedback(task_name)


# --------------------------------------------------------------------------- flows

DATA_STAGES = ("validate",)  # ingest -> clean -> dedupe -> split -> validate (DVC resolves upstream)
TRAIN_STAGES = ("train@queue", "train@priority", "evaluate")
EVAL_STAGES = ("rag_eval", "incident_eval")


@flow(name="training-pipeline", log_prints=True)
def training_pipeline(
    pull: bool = True,
    promote_models: bool = True,
    reclassify: bool = True,
    push: bool = False,
) -> dict[str, Any]:
    """End-to-end lifecycle: data -> train -> evaluate -> gate -> promote -> serve -> monitor."""
    logger = get_run_logger()
    summary: dict[str, Any] = {
        "flow": "training-pipeline",
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stages": [],
        "promotions": [],
    }
    if pull:
        summary["dvc_pull"] = dvc_pull()

    # 1. data + training. Sequential on purpose: `dvc repro` holds a repository lock, and
    #    each stage already skips itself when nothing it depends on has changed.
    for target in (*DATA_STAGES, *TRAIN_STAGES, *EVAL_STAGES):
        summary["stages"].append(dvc_repro(target))

    # 2. absolute quality gate on the champion metrics files
    gate = quality_gate()
    summary["gate_passed"] = gate["passed"]

    # 3. champion / challenger: only a *new* challenger is sent to promotion, so a re-run
    #    with nothing retrained does not overwrite the last promotion record.
    promoted_any = False
    for name in TASKS:
        before = registry_state(name)
        if not promote_models:
            summary["promotions"].append({"task": name, "skipped": "promotion disabled", **before})
        elif not gate["passed"]:
            summary["promotions"].append({"task": name, "skipped": "quality gate failed", **before})
        elif before["challenger"] is None or before["challenger"] == before["champion"]:
            summary["promotions"].append({"task": name, "skipped": "no new challenger", **before})
        else:
            decision = promote(name)
            promoted_any = promoted_any or decision["promoted"]
            summary["promotions"].append(decision)

    # 4. serving side effects of a new champion
    if promoted_any and reclassify:
        summary["reclassify"] = reclassify_open_tickets()
    summary["drift"] = drift_check()

    if push and gate["passed"]:
        summary["dvc_push"] = _dvc_push()

    summary["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _publish(summary)
    if not gate["passed"]:
        raise GateFailed(gate["report"].split("MODEL GATE FAILED:")[-1].strip())
    logger.info("training-pipeline finished; promoted any: %s", promoted_any)
    return summary


@task(name="dvc-push", retries=2, retry_delay_seconds=30, cache_policy=NO_CACHE)
def _dvc_push() -> bool:
    return _dvc("push").returncode == 0


@flow(name="drift-monitor", log_prints=True)
def drift_monitor(auto_retrain: bool = False, min_current_rows: int = 200) -> dict[str, Any]:
    """Daily drift check. A retrain is only triggered on a sample large enough to trust:
    a few dozen live tickets always look "drifted" against 16k training tickets."""
    logger = get_run_logger()
    report = drift_check()
    enough = (report.get("n_current") or 0) >= min_current_rows
    report["sample_large_enough"] = enough
    report["action"] = "none"
    if report.get("dataset_drift") and enough:
        logger.warning("Data drift on %s live tickets (%.0f%% of features)",
                       report["n_current"], 100 * (report.get("share_of_drifted_columns") or 0))
        report["action"] = "retrain" if auto_retrain else "alert"
        if auto_retrain:
            training_pipeline(pull=False)
    elif report.get("dataset_drift"):
        logger.info("Drift flagged on only %s live tickets (< %s): recorded, no action",
                    report.get("n_current"), min_current_rows)
    _publish({"flow": "drift-monitor", **report}, write_summary=False)
    return report


@flow(name="feedback-retrain", log_prints=True)
def feedback_retrain_flow(tasks: tuple[str, ...] = TASKS, promote_models: bool = True) -> dict[str, Any]:
    """Human-in-the-loop: retrain on agent corrections, then the same promotion gates."""
    results: dict[str, Any] = {"flow": "feedback-retrain", "tasks": {}}
    for name in tasks:
        outcome = feedback_retrain(name)
        if promote_models and outcome.get("status") != "no_feedback":
            outcome["promotion"] = promote(name)
        results["tasks"][name] = outcome
    _publish(results, write_summary=False)
    return results


# --------------------------------------------------------------------------- reporting


def _publish(summary: dict[str, Any], *, write_summary: bool = True) -> None:
    """Write the run summary to reports/ and show it in the Prefect UI as a markdown artifact."""
    if write_summary:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        RUN_SUMMARY.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    lines = [f"# {summary.get('flow')}", ""]
    if summary.get("stages"):
        lines += ["| DVC stage | status | seconds |", "|---|---|---|"]
        lines += [f"| {s['target']} | {s['status']} | {s['seconds']} |" for s in summary["stages"]]
        lines.append("")
    if "gate_passed" in summary:
        lines.append(f"**Quality gate:** {'passed' if summary['gate_passed'] else 'FAILED'}")
        lines.append("")
    for p in summary.get("promotions", []):
        if "skipped" in p:
            lines.append(f"- {p['task']}: promotion skipped ({p['skipped']}); "
                         f"@champion v{p.get('champion')}")
        else:
            lines.append(f"- {p['task']}: v{p['version']} "
                         f"{'promoted' if p['promoted'] else 'rejected: ' + '; '.join(p['reasons'])}")
    drift = summary.get("drift") or (summary if "dataset_drift" in summary else None)
    if drift:
        lines.append(f"- drift: {drift.get('dataset_drift')} on {drift.get('n_current')} live tickets "
                     f"({drift.get('method')})")
    try:
        create_markdown_artifact(markdown="\n".join(lines), key=str(summary.get("flow")),
                                 description="Support Copilot pipeline run")
    except Exception:  # artifacts need an API; never fail a run over the summary
        pass


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="flow", required=True)
    t = sub.add_parser("training", help="full lifecycle")
    t.add_argument("--no-pull", action="store_true")
    t.add_argument("--no-promote", action="store_true")
    t.add_argument("--no-reclassify", action="store_true")
    t.add_argument("--push", action="store_true", help="dvc push when the gate passes")
    d = sub.add_parser("drift", help="drift monitor")
    d.add_argument("--auto-retrain", action="store_true")
    d.add_argument("--min-current-rows", type=int, default=200)
    f = sub.add_parser("feedback", help="retrain on human corrections")
    f.add_argument("--task", choices=TASKS, action="append")
    f.add_argument("--no-promote", action="store_true")
    args = parser.parse_args(argv)

    if args.flow == "training":
        state = training_pipeline(pull=not args.no_pull, promote_models=not args.no_promote,
                                  reclassify=not args.no_reclassify, push=args.push,
                                  return_state=True)
    elif args.flow == "drift":
        state = drift_monitor(auto_retrain=args.auto_retrain,
                              min_current_rows=args.min_current_rows, return_state=True)
    else:
        state = feedback_retrain_flow(tasks=tuple(args.task or TASKS),
                                      promote_models=not args.no_promote, return_state=True)
    return 0 if state.is_completed() else 1


if __name__ == "__main__":
    sys.exit(main())
