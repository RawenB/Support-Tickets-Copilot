"""Accounts, password checks and page access."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from copilot import auth
from copilot.db import repository as repo

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_password_is_hashed_and_checked():
    auth.create_user("Lead@Example.com", "Team Lead", "correct horse", role="admin")
    with repo._connect() as conn:
        row = dict(conn.execute("SELECT * FROM agents").fetchone())
    assert "correct horse" not in str(row), "plain password must never be stored"
    assert auth.authenticate("lead@example.com", "correct horse")["role"] == "admin"
    assert auth.authenticate("lead@example.com", "wrong password") is None
    assert auth.authenticate("nobody@example.com", "correct horse") is None


def test_account_rules():
    auth.create_user("a@example.com", "A", "longenough")
    with pytest.raises(ValueError):
        auth.create_user("a@example.com", "A again", "longenough")
    with pytest.raises(ValueError):
        auth.create_user("b@example.com", "B", "short")
    with pytest.raises(ValueError):
        auth.create_user("not-an-email", "C", "longenough")
    with pytest.raises(ValueError):
        auth.create_user("d@example.com", "D", "longenough", role="root")


def test_disabled_account_cannot_sign_in_and_password_can_change():
    auth.create_user("c@example.com", "C", "first-password")
    auth.set_password("c@example.com", "second-password")
    assert auth.authenticate("c@example.com", "first-password") is None
    assert auth.authenticate("c@example.com", "second-password")
    auth.set_active("c@example.com", False)
    assert auth.authenticate("c@example.com", "second-password") is None


def test_app_requires_sign_in(monkeypatch):
    monkeypatch.delenv("COPILOT_DEMO_MODE", raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert [b.label for b in at.button if "Send reply" in b.label] == []
    assert any("Agent email" in t.label for t in at.text_input)


def test_sign_in_with_valid_credentials(monkeypatch):
    monkeypatch.delenv("COPILOT_DEMO_MODE", raising=False)
    auth.create_user("agent@example.com", "Agent", "agent-password")
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input(key="agent_email").input("agent@example.com")
    at.text_input(key="agent_password").input("wrong-password")
    at.button[0].click().run()
    assert "user" not in at.session_state
    at.text_input(key="agent_password").input("agent-password")
    at.button[0].click().run()
    assert at.session_state["user"]["email"] == "agent@example.com"


def test_admin_toggle_only_for_admins(monkeypatch):
    monkeypatch.delenv("COPILOT_DEMO_MODE", raising=False)
    for role, expected in (("agent", 0), ("admin", 1)):
        at = AppTest.from_file(APP, default_timeout=60)
        at.session_state["user"] = {"email": f"{role}@example.com", "name": role, "role": role, "active": True}
        at.run()
        assert not at.exception
        assert len([t for t in at.toggle if t.label == "Admin mode"]) == expected
