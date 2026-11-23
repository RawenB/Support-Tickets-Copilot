"""Deliver agent replies to customers: SMTP email when configured, otherwise an outbox.

Every reply is recorded in the ``outbox`` table with its delivery status:

- ``sent``    delivered by SMTP
- ``queued``  email is not configured; the reply waits in the outbox
- ``failed``  the SMTP server refused it (the error is stored)

Configure email with environment variables (see .env.example):
SMTP_HOST, SMTP_PORT (587), SMTP_USER, SMTP_PASSWORD, SMTP_FROM, SMTP_STARTTLS (true).

    python -m copilot.delivery list            # show the outbox
    python -m copilot.delivery flush           # send queued/failed replies once SMTP is set
"""

from __future__ import annotations

import argparse
import os
import smtplib
import ssl
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any

from copilot.db import repository as repo


@dataclass
class Delivery:
    status: str  # sent | queued | failed
    channel: str  # email | outbox
    detail: str
    outbox_id: int | None = None

    @property
    def ok(self) -> bool:
        return self.status in {"sent", "queued"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ensure_table() -> None:
    with repo._connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS outbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL,
                recipient TEXT,
                subject TEXT NOT NULL,
                body TEXT NOT NULL,
                status TEXT NOT NULL,
                channel TEXT NOT NULL,
                error TEXT,
                agent TEXT,
                created_at TEXT NOT NULL,
                sent_at TEXT
            )
            """
        )


def smtp_settings() -> dict[str, Any] | None:
    host = os.environ.get("SMTP_HOST", "").strip()
    if not host:
        return None
    return {
        "host": host,
        "port": int(os.environ.get("SMTP_PORT", "587")),
        "user": os.environ.get("SMTP_USER", ""),
        "password": os.environ.get("SMTP_PASSWORD", ""),
        "sender": os.environ.get("SMTP_FROM") or os.environ.get("SMTP_USER", ""),
        "starttls": os.environ.get("SMTP_STARTTLS", "true").lower() in {"1", "true", "yes"},
    }


def _send_email(settings: dict[str, Any], recipient: str, subject: str, body: str) -> None:
    message = EmailMessage()
    message["From"] = settings["sender"]
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)
    with smtplib.SMTP(settings["host"], settings["port"], timeout=20) as server:
        if settings["starttls"]:
            server.starttls(context=ssl.create_default_context())
        if settings["user"]:
            server.login(settings["user"], settings["password"])
        server.send_message(message)


def deliver_reply(ticket: dict[str, Any], body: str, *, agent: str = "agent") -> Delivery:
    """Send (or queue) a reply and record it in the outbox."""
    _ensure_table()
    recipient = str(ticket.get("customer_email") or "").strip()
    subject = f"Re: {ticket.get('subject') or 'your support request'} [{ticket.get('ticket_id')}]"
    settings = smtp_settings()
    if settings is None or not recipient:
        status, channel, error = "queued", "outbox", None
        detail = (
            "Reply saved to the outbox (email delivery is not configured)."
            if settings is None
            else "Reply saved to the outbox (the ticket has no customer email)."
        )
    else:
        try:
            _send_email(settings, recipient, subject, body)
            status, channel, error, detail = "sent", "email", None, f"Reply emailed to {recipient}."
        except Exception as exc:  # network / auth / refused recipient
            status, channel, error = "failed", "email", f"{type(exc).__name__}: {exc}"
            detail = f"Email could not be sent ({type(exc).__name__}). The reply is kept in the outbox."
    with repo._connect() as connection:
        cursor = connection.execute(
            "INSERT INTO outbox (ticket_id, recipient, subject, body, status, channel, error, agent,"
            " created_at, sent_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(ticket.get("ticket_id")), recipient or None, subject, body, status, channel, error,
             agent, _now(), _now() if status == "sent" else None),
        )
        outbox_id = int(cursor.lastrowid)
    return Delivery(status, channel, detail, outbox_id)


def list_outbox(limit: int = 50) -> list[dict[str, Any]]:
    _ensure_table()
    with repo._connect() as connection:
        rows = connection.execute("SELECT * FROM outbox ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(row) for row in rows]


def flush_outbox() -> dict[str, int]:
    """Retry every queued or failed email now that SMTP may be configured."""
    settings = smtp_settings()
    if settings is None:
        raise RuntimeError("SMTP_HOST is not set; nothing can be sent.")
    _ensure_table()
    with repo._connect() as connection:
        pending = connection.execute(
            "SELECT * FROM outbox WHERE status IN ('queued', 'failed') AND recipient IS NOT NULL"
        ).fetchall()
    counts = {"sent": 0, "failed": 0}
    for row in pending:
        try:
            _send_email(settings, row["recipient"], row["subject"], row["body"])
            status, error, sent_at = "sent", None, _now()
        except Exception as exc:
            status, error, sent_at = "failed", f"{type(exc).__name__}: {exc}", None
        counts[status] += 1
        with repo._connect() as connection:
            connection.execute(
                "UPDATE outbox SET status = ?, channel = 'email', error = ?, sent_at = ? WHERE id = ?",
                (status, error, sent_at, row["id"]),
            )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["list", "flush"])
    args = parser.parse_args()
    if args.command == "flush":
        print(flush_outbox())
        return
    for row in list_outbox():
        print(f"#{row['id']} {row['status']:6} {row['ticket_id']} -> {row['recipient']}  {row['subject']}")


if __name__ == "__main__":
    main()
