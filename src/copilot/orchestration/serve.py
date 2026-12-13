"""Run the Support Copilot flows on a schedule (long-running process).

    python -m copilot.orchestration.serve            # or: make orchestrate

Schedules (Europe/Paris):
- training-pipeline  every Sunday 02:00   DVC skips everything if nothing changed
- drift-monitor      every day 06:00      alert only; retraining stays a human decision
- feedback-retrain   on demand only       (Prefect UI "Run" button or the CLI)

Runs, logs, retries and the markdown summary of each run are visible in the Prefect UI
(`prefect server start` -> http://127.0.0.1:4200, or the `prefect` service in docker compose).
"""

from __future__ import annotations

from prefect import serve
from prefect.schedules import Cron

from copilot.orchestration.flows import drift_monitor, feedback_retrain_flow, training_pipeline

TIMEZONE = "Europe/Paris"


def main() -> None:
    serve(
        training_pipeline.to_deployment(
            name="weekly-retrain",
            schedule=Cron("0 2 * * 0", timezone=TIMEZONE),
            parameters={"pull": True, "promote_models": True, "reclassify": True, "push": False},
            tags=["training"],
        ),
        drift_monitor.to_deployment(
            name="daily-drift",
            schedule=Cron("0 6 * * *", timezone=TIMEZONE),
            parameters={"auto_retrain": False, "min_current_rows": 200},
            tags=["monitoring"],
        ),
        feedback_retrain_flow.to_deployment(name="on-demand", tags=["training", "human-feedback"]),
    )


if __name__ == "__main__":
    main()
