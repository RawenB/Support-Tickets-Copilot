"""Signed-in agent for the current Streamlit session."""

from __future__ import annotations

import time
from typing import Any

import streamlit as st

from copilot import auth

DEMO_USER = {"email": "demo@support-copilot.local", "name": "Demo admin", "role": "admin", "active": True}
MAX_FAILURES = 5
LOCKOUT_SECONDS = 60


def current_user() -> dict[str, Any] | None:
    return st.session_state.get("user")


def current_agent() -> str:
    """Identity written to the audit log for every action."""
    user = current_user()
    return str(user["email"]) if user else "unknown"


def is_admin() -> bool:
    user = current_user()
    return bool(user and user.get("role") == "admin")


def sign_in(email: str, password: str) -> tuple[bool, str]:
    """Check credentials, with a short lockout after repeated failures in this session."""
    locked_until = float(st.session_state.get("login_locked_until", 0))
    if time.time() < locked_until:
        return False, f"Too many failed attempts. Try again in {int(locked_until - time.time()) + 1} s."
    user = auth.authenticate(email, password)
    if user is None:
        failures = int(st.session_state.get("login_failures", 0)) + 1
        st.session_state["login_failures"] = failures
        if failures >= MAX_FAILURES:
            st.session_state["login_locked_until"] = time.time() + LOCKOUT_SECONDS
            st.session_state["login_failures"] = 0
        return False, "Email or password is incorrect."
    st.session_state["user"] = user
    st.session_state["login_failures"] = 0
    return True, f"Signed in as {user['name']}."


def sign_out() -> None:
    for key in ("user", "admin_mode"):
        st.session_state.pop(key, None)
