"""Re-score open tickets with the current champion models (run after a promotion).

Tickets a human already handled are left alone: resolved or escalated tickets and tickets
with a stored correction keep their labels, so agent decisions are never overwritten.

    python -m copilot.models.reclassify            # update open tickets
    python -m copilot.models.reclassify --dry-run  # show what would change
"""

from __future__ import annotations

import argparse
import json

from copilot.data.text import build_text
from copilot.db import repository as repo
from copilot.models.predict import predict

FINAL_STATUSES = {"resolved", "escalated", "closed"}


def reclassify(*, dry_run: bool = False) -> dict:
    repo.initialize_database()
    with repo._connect() as connection:
        corrected = {row[0] for row in connection.execute("SELECT DISTINCT ticket_id FROM corrections")}
    tickets = [t for t in repo.list_tickets()
               if str(t.get("status", "")).lower() not in FINAL_STATUSES and t["ticket_id"] not in corrected]
    if not tickets:
        return {"updated": 0, "skipped_handled": len(corrected), "changes": []}
    texts = [build_text(t.get("subject"), t.get("body")) for t in tickets]
    queues = predict(texts, task="queue")
    priorities = predict(texts, task="priority")
    changes = []
    for ticket, queue, priority in zip(tickets, queues, priorities):
        confidence = round(min(queue["confidence"], priority["confidence"]), 4)
        change = {
            "ticket_id": ticket["ticket_id"],
            "queue": [ticket.get("queue"), queue["label"]],
            "priority": [ticket.get("priority"), priority["label"]],
            "confidence": [ticket.get("confidence"), confidence],
            "similarity": [ticket.get("similarity"), queue.get("similarity")],
        }
        changes.append(change)
        if not dry_run:
            repo.update_ticket_fields(ticket["ticket_id"], queue=queue["label"],
                                      priority=priority["label"], confidence=confidence,
                                      similarity=queue.get("similarity"))
    return {"updated": 0 if dry_run else len(changes), "dry_run": dry_run, "changes": changes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    print(json.dumps(reclassify(dry_run=parser.parse_args().dry_run), indent=2))


if __name__ == "__main__":
    main()
