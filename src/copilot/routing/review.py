"""The single rule that decides whether a ticket needs human review.

A ticket goes to review when the models are unsure (confidence below ``review_threshold``)
or when it is unlike any ticket the models were trained on (similarity below
``review_similarity_threshold``). The second check exists because the models are often
confidently wrong on unfamiliar tickets: on the test split, adding it cuts wrongly
auto-routed tickets from 39 to 9 (queue) and from 83 to 15 (priority), while the share sent
to review rises from 35% to 41% and from 29% to 38%.

``similarity`` is ``None`` for tickets scored by an older model artifact; only the
confidence check applies to them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIDENCE_THRESHOLD = 0.70
DEFAULT_SIMILARITY_THRESHOLD = 0.60


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    return payload if isinstance(payload, dict) else {}


def _threshold(key: str, default: float) -> float:
    """Read ``key`` from configs/routing.yaml (``routing:``), then params.yaml, then default."""
    value = _read_yaml(PROJECT_ROOT / "configs" / "routing.yaml").get("routing", {}).get(key)
    if value is None:
        value = _read_yaml(PROJECT_ROOT / "params.yaml").get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def confidence_threshold() -> float:
    return _threshold("review_threshold", DEFAULT_CONFIDENCE_THRESHOLD)


def similarity_threshold() -> float:
    return _threshold("review_similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD)


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def review_reasons(
    confidence: Any,
    similarity: Any = None,
    *,
    confidence_min: float | None = None,
    similarity_min: float | None = None,
) -> list[str]:
    """Return why a prediction needs review: ``low_confidence`` and/or ``unfamiliar``."""
    confidence_min = confidence_threshold() if confidence_min is None else float(confidence_min)
    similarity_min = similarity_threshold() if similarity_min is None else float(similarity_min)
    reasons = []
    conf = _as_float(confidence)
    if conf is None or conf < confidence_min:
        reasons.append("low_confidence")
    sim = _as_float(similarity)
    if sim is not None and sim < similarity_min:
        reasons.append("unfamiliar")
    return reasons


def needs_review(
    confidence: Any,
    similarity: Any = None,
    *,
    confidence_min: float | None = None,
    similarity_min: float | None = None,
) -> bool:
    return bool(review_reasons(confidence, similarity, confidence_min=confidence_min,
                               similarity_min=similarity_min))


def ticket_needs_review(
    ticket: Mapping[str, Any],
    *,
    confidence_min: float | None = None,
    similarity_min: float | None = None,
) -> bool:
    """``needs_review`` for a stored ticket dict (``confidence`` and optional ``similarity``)."""
    return needs_review(ticket.get("confidence"), ticket.get("similarity"),
                        confidence_min=confidence_min, similarity_min=similarity_min)
