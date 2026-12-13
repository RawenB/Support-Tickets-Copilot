"""Route incoming tickets to queues and review flows based on model confidence and familiarity."""

from __future__ import annotations

from typing import Any

from copilot.routing.review import review_reasons


def route_ticket(
    ticket: dict[str, Any],
    *,
    confidence: float,
    threshold: float = 0.70,
    similarity: float | None = None,
    similarity_threshold: float | None = None,
    default_queue: str = "manual_review",
) -> dict[str, Any]:
    """Return a routing decision with an explicit human-review flag.

    ``similarity`` is the ticket's highest similarity to the training tickets; when it is
    below ``similarity_threshold`` the ticket is sent to review even if the model is confident.
    """
    queue = str(ticket.get("queue") or ticket.get("predicted_queue") or "general")
    reasons = review_reasons(confidence, similarity, confidence_min=threshold,
                             similarity_min=similarity_threshold)
    is_review_required = bool(reasons)

    if is_review_required:
        queue = default_queue

    return {
        "ticket_id": ticket.get("ticket_id"),
        "queue": queue,
        "priority": ticket.get("priority"),
        "confidence": float(confidence),
        "similarity": None if similarity is None else float(similarity),
        "require_human_review": is_review_required,
        "review_reasons": reasons,
    }
