"""REST API: ticket intake and model predictions.

    uvicorn app.api:api --port 8000          # docs at http://localhost:8000/docs

Endpoints
- GET  /health            service and model status (no key needed)
- POST /predict           queue + priority for a text, nothing stored
- POST /tickets           create a ticket: classify, store, draft a grounded reply
- GET  /tickets/{id}      ticket with its predictions and latest draft
- GET  /metrics           Prometheus metrics (requests, latency, predictions, model and drift state)

Every request is timed and counted; every prediction and error is written as one JSON line to
logs/predictions.jsonl (see copilot.monitoring.telemetry). Responses carry an X-Request-ID.

Write endpoints require the ``X-API-Key`` header to match ``COPILOT_API_KEY``. When that
variable is not set the API runs in local development mode without a key, and /health says
so; set it in any shared deployment (the Docker image refuses to start without it).
"""

from __future__ import annotations

import hmac
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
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
from copilot.monitoring import telemetry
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
    version="0.4.0",
    description="Ticket intake and queue / priority predictions for Support Copilot.",
)


@api.middleware("http")
async def observe_requests(request: Request, call_next):
    """Time and count every request; log every error as structured JSON."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
    request.state.request_id = request_id
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as error:  # unhandled: count it, log it, let FastAPI answer 500
        endpoint = getattr(request.scope.get("route"), "path", request.url.path)
        telemetry.ERRORS.labels(endpoint=endpoint, status="500").inc()
        telemetry.REQUESTS.labels(endpoint=endpoint, method=request.method, status="500").inc()
        telemetry.log_event("error", request_id=request_id, endpoint=endpoint, status=500,
                            error=type(error).__name__, detail=str(error)[:300])
        raise
    elapsed = time.perf_counter() - started
    endpoint = getattr(request.scope.get("route"), "path", "unmatched")
    telemetry.REQUESTS.labels(endpoint=endpoint, method=request.method,
                              status=str(response.status_code)).inc()
    telemetry.LATENCY.labels(endpoint=endpoint).observe(elapsed)
    if response.status_code >= 400:
        telemetry.ERRORS.labels(endpoint=endpoint, status=str(response.status_code)).inc()
        telemetry.log_event("error", request_id=request_id, endpoint=endpoint,
                            status=response.status_code, latency_ms=round(elapsed * 1000, 2))
    response.headers["X-Request-ID"] = request_id
    return response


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


def _predict(subject: str, body: str, *, request_id: str = "", endpoint: str = "") -> Prediction:
    text = build_text(subject, body)
    started = time.perf_counter()
    try:
        queue = predict_module.predict(text, task="queue")
        priority = predict_module.predict(text, task="priority")
    except FileNotFoundError as error:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Models are not available: run `dvc pull`.") from error
    confidence = min(queue["confidence"], priority["confidence"])
    similarity = queue.get("similarity")
    reasons = review_reasons(confidence, similarity, confidence_min=get_review_threshold())
    prediction = Prediction(
        queue=queue["label"],
        queue_confidence=queue["confidence"],
        priority=priority["label"],
        priority_confidence=priority["confidence"],
        similarity=similarity,
        needs_review=bool(reasons),
        review_reasons=reasons,
    )
    telemetry.record_prediction("queue", prediction.queue, prediction.queue_confidence)
    telemetry.record_prediction("priority", prediction.priority, prediction.priority_confidence)
    if prediction.needs_review:
        telemetry.NEEDS_REVIEW.inc()
    telemetry.log_event(
        "prediction",
        request_id=request_id,
        endpoint=endpoint,
        queue=prediction.queue,
        queue_confidence=round(prediction.queue_confidence, 4),
        priority=prediction.priority,
        priority_confidence=round(prediction.priority_confidence, 4),
        needs_review=prediction.needs_review,
        review_reasons=prediction.review_reasons,
        similarity=prediction.similarity,
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
        text_chars=len(text),  # the text itself is never logged
        model_path=str(queue.get("model_path", "")),
    )
    return prediction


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
        "environment": os.environ.get("COPILOT_ENV", "dev"),
        "version": api.version,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


@api.get("/metrics", include_in_schema=True, tags=["monitoring"])
def metrics() -> Response:
    """Prometheus scrape endpoint (no key: it holds no ticket data)."""
    payload, content_type = telemetry.metrics_payload()
    return Response(content=payload, media_type=content_type)


@api.post("/predict", response_model=Prediction, dependencies=[Depends(require_api_key)])
def predict(ticket: TicketText, request: Request) -> Prediction:
    return _predict(ticket.subject, ticket.body,
                    request_id=getattr(request.state, "request_id", ""), endpoint="/predict")


@api.post("/tickets", response_model=TicketOut, status_code=status.HTTP_201_CREATED,
          dependencies=[Depends(require_api_key)])
def create_ticket(ticket: TicketIn, request: Request) -> TicketOut:
    ticket_id = f"API-{uuid.uuid4().hex[:8].upper()}"
    prediction = _predict(ticket.subject, ticket.body,
                          request_id=getattr(request.state, "request_id", ""), endpoint="/tickets")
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
