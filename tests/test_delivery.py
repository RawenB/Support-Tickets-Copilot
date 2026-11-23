"""Reply delivery: SMTP when configured, outbox otherwise, never silently dropped."""
from __future__ import annotations

import smtplib

import pytest

from copilot import delivery

TICKET = {"ticket_id": "D-1", "subject": "Refund", "customer_email": "customer@example.com"}


class FakeSMTP:
    sent: list = []
    fail = False

    def __init__(self, host, port, timeout=None):
        self.host = host

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self, context=None):
        pass

    def login(self, user, password):
        pass

    def send_message(self, message):
        if FakeSMTP.fail:
            raise smtplib.SMTPRecipientsRefused({message["To"]: (550, b"no such user")})
        FakeSMTP.sent.append(message)


@pytest.fixture()
def smtp(monkeypatch):
    FakeSMTP.sent, FakeSMTP.fail = [], False
    monkeypatch.setattr(delivery.smtplib, "SMTP", FakeSMTP)
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_FROM", "support@example.com")
    return FakeSMTP


def test_without_smtp_reply_is_queued_in_outbox(monkeypatch):
    monkeypatch.delenv("SMTP_HOST", raising=False)
    result = delivery.deliver_reply(TICKET, "Your refund is on its way.", agent="a@example.com")
    assert result.ok and result.status == "queued"
    [row] = delivery.list_outbox()
    assert row["status"] == "queued" and row["body"] == "Your refund is on its way."


def test_with_smtp_reply_is_emailed(smtp):
    result = delivery.deliver_reply(TICKET, "Done.", agent="a@example.com")
    assert result.status == "sent"
    [message] = smtp.sent
    assert message["To"] == "customer@example.com" and "[D-1]" in message["Subject"]


def test_failed_email_is_kept_and_can_be_retried(smtp):
    smtp.fail = True
    result = delivery.deliver_reply(TICKET, "Done.")
    assert not result.ok and delivery.list_outbox()[0]["status"] == "failed"
    smtp.fail = False
    assert delivery.flush_outbox() == {"sent": 1, "failed": 0}
    assert delivery.list_outbox()[0]["status"] == "sent"


def test_send_reply_keeps_ticket_open_when_email_fails(smtp, make_ticket):
    from app.services.ticket_service import send_reply
    from copilot.db import repository as repo

    make_ticket("D-2")
    smtp.fail = True
    result = send_reply("D-2", text="We fixed it.", agent="a@example.com")
    assert not result.ok
    ticket = next(t for t in repo.list_tickets() if t["ticket_id"] == "D-2")
    assert ticket["status"] != "resolved"
