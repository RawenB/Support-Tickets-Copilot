"""Model performance in production, measured from what agents did with the predictions.

A ticket counts as *reviewed* when an agent either confirmed its routing (action
``confirmed``: the prediction was right) or corrected it (a row in ``corrections``: right
only if the agent kept the predicted label). Live accuracy = correct / reviewed, per task.
These are the only ground-truth labels available in production.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from copilot.db import repository


def live_accuracy() -> dict[str, Any]:
    empty = {"n_reviewed": 0, "n_corrected": 0, "queue_accuracy": None, "priority_accuracy": None}
    path = repository.DB_PATH
    if not path.exists():
        return empty
    try:
        with sqlite3.connect(str(path), timeout=5.0) as connection:
            confirmed = {
                row[0] for row in connection.execute(
                    "SELECT DISTINCT ticket_id FROM ticket_actions WHERE action = 'confirmed'")
            }
            # the latest correction per ticket is the agent's final answer
            corrections = connection.execute(
                """
                SELECT c.ticket_id, c.predicted_queue, c.final_queue,
                       c.predicted_priority, c.final_priority
                FROM corrections c
                JOIN (SELECT ticket_id, MAX(id) AS id FROM corrections GROUP BY ticket_id) last
                  ON last.id = c.id
                """
            ).fetchall()
    except sqlite3.Error:
        return empty
    corrected = {row[0]: row for row in corrections}
    reviewed = confirmed | set(corrected)
    if not reviewed:
        return empty
    queue_ok = priority_ok = 0
    for ticket_id in reviewed:
        row = corrected.get(ticket_id)
        if row is None:  # confirmed without correction
            queue_ok += 1
            priority_ok += 1
            continue
        queue_ok += int((row[1] or "").lower() == (row[2] or "").lower())
        priority_ok += int((row[3] or "").lower() == (row[4] or "").lower())
    n = len(reviewed)
    return {
        "n_reviewed": n,
        "n_corrected": len(corrected),
        "queue_accuracy": round(queue_ok / n, 4),
        "priority_accuracy": round(priority_ok / n, 4),
    }
