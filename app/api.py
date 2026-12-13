"""REST API: ticket intake and model predictions.

    uvicorn app.api:api --port 8000          # docs at http://localhost:8000/docs

Endpoints
- GET  /health            service and model status (no key needed)
- POST /predict           queue + priority for a text, nothing stored
- POST /tickets           create a ticket: classify, store, draft a grounded reply
- GET  /tickets/{id}      ticket with its predictions and latest draft

Write endpoints require the ``X-API-Key`` header to match ``COPILOT_API_KEY``. When that
variable is not set the API runs in local development mode without a key, and /health says
so; set it in any shared deployment (the Docker image refuses to start without it).
"""

from __future__ import annotations

import hmac
import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, EmailStr, Field

from app.services.ticket_service import (
    ensure_first_draft,
    get_review_threshold,
    get_ticket_by_id,
    get_ticket_sources,
)
from copilot.data.text import build_text
from copilot.incidents.simulate_stream import insert_ticket_event
from copilot.models import predict as predict_module
from copilot.routing.review import review_reasons

logger = logging.getLogger("support_copilot.api")

@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load both models and the embedding model once at startup, not on the first request."""
    if os.environ.get("COPILOT_SKIP_WARMUP", "").lower() not in {"1", "true", "yes"}:
        for task in ("queue", "priority"):
            try:
                predict_module.predict("warm up", task=task)
            except FileNotFoundError:
                logger.warning("%s model not found; /health will report degraded.", task)
    yield


api = FastAPI(
    lifespan=lifespan,
    title="Support Copilot API",
    version="0.3.0",
    description="Ticket intake and queue / priority predictions for Support Copilot.",
)


# --------------------------------------------------------------------------- schemas


class TicketText(BaseModel):
    subject: str = Field("", max_length=500, examples=["Invoice charged twice"])
    body: str = Field(..., min_length=1, max_length=20000, examples=["My card was billed two times."])


class TicketIn(TicketText):
    customer_name: str = Field("", max_length=200)
    customer_email: EmailStr


class Prediction(BaseModel):
    queue: str
    queue_confidence: float
    priority: str
    priority_confidence: float
    # Highest similarity to the training tickets (None if the model predates this field).
    similarity: Optional[float] = None
    needs_review: bool
    review_reasons: list[str] = []


class TicketOut(BaseModel):
    ticket_id: str
    status: str
    prediction: Prediction
    draft: Optional[str] = None
    sources: list[str] = []


# --------------------------------------------------------------------------- helpers


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("COPILOT_API_KEY", "")
    if not expected:
        return  # local development mode (reported by /health)
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid X-API-Key header.")


def _predict(subject: str, body: str) -> Prediction:
    text = build_text(subject, body)
    try:
        queue = predict_module.predict(text, task="queue")
        priority = predict_module.predict(text, task="priority")
    except FileNotFoundError as error:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Models are not available: run `dvc pull`.") from error
    confidence = min(queue["confidence"], priority["confidence"])
    similarity = queue.get("similarity")
    reasons = review_reasons(confidence, similarity, confidence_min=get_review_threshold())
    return Prediction(
        queue=queue["label"],
        queue_confidence=queue["confidence"],
        priority=priority["label"],
        priority_confidence=priority["confidence"],
        similarity=similarity,
        needs_review=bool(reasons),
        review_reasons=reasons,
    )


# --------------------------------------------------------------------------- routes


@api.get("/health")
def health() -> dict:
    models = {}
    for task in ("queue", "priority"):
        try:
            models[task] = predict_module._resolve_model(task, None)[1] is not None
        except FileNotFoundError:
            models[task] = False
    return {
        "status": "ok" if all(models.values()) else "degraded",
        "models_loaded": models,
        "auth": "api-key" if os.environ.get("COPILOT_API_KEY") else "disabled (local development)",
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


@api.post("/predict", response_model=Prediction, dependencies=[Depends(require_api_key)])
def predict(ticket: TicketText) -> Prediction:
    return _predict(ticket.subject, ticket.body)


@api.post("/tickets", response_model=TicketOut, status_code=status.HTTP_201_CREATED,
          dependencies=[Depends(require_api_key)])
def create_ticket(ticket: TicketIn) -> TicketOut:
    prediction = _predict(ticket.subject, ticket.body)
    ticket_id = f"API-{uuid.uuid4().hex[:8].upper()}"
    insert_ticket_event(
        ticket_id=ticket_id,
        subject=ticket.subject.strip() or ticket.body.strip()[:80],
        body=ticket.body.strip(),
        queue=prediction.queue,
        priority=prediction.priority,
        customer_email=str(ticket.customer_email),
        customer_name=ticket.customer_name or None,
        confidence=min(prediction.queue_confidence, prediction.priority_confidence),
        similarity=prediction.similarity,
    )
    draft = ensure_first_draft(ticket_id) or {}
    stored = get_ticket_by_id(ticket_id) or {}
    return TicketOut(
        ticket_id=ticket_id,
        status=str(stored.get("status", "new")),
        prediction=prediction,
        draft=draft.get("text"),
        sources=[str(s.get("id")) for s in get_ticket_sources(stored)] if stored else [],
    )


@api.get("/tickets/{ticket_id}", response_model=TicketOut, dependencies=[Depends(require_api_key)])
def read_ticket(ticket_id: str) -> TicketOut:
    stored = get_ticket_by_id(ticket_id)
    if stored is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Ticket {ticket_id} not found.")
    confidence = float(stored.get("confidence") or 0.0)
    similarity = stored.get("similarity")
    reasons = review_reasons(confidence, similarity, confidence_min=get_review_threshold())
    draft = ensure_first_draft(ticket_id) or {}
    return TicketOut(
        ticket_id=ticket_id,
        status=str(stored.get("status", "new")),
        prediction=Prediction(
            queue=str(stored.get("queue")),
            queue_confidence=confidence,
            priority=str(stored.get("priority")),
            priority_confidence=confidence,
            similarity=similarity,
            needs_review=bool(reasons),
            review_reasons=reasons,
        ),
        draft=draft.get("text"),
        sources=[str(s.get("id")) for s in get_ticket_sources(stored)],
    )
