"""Agent accounts: password hashing, roles and a small CLI to manage users.

Passwords are stored as PBKDF2-HMAC-SHA256 hashes with a per-user random salt; plain
passwords are never written anywhere. Two roles exist: ``agent`` (workspace pages) and
``admin`` (workspace + model, data and pipeline administration).

    python -m copilot.auth add --email lead@example.com --name "Team Lead" --role admin
    python -m copilot.auth list
    python -m copilot.auth passwd --email lead@example.com
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import os
import re
import secrets
import sys
from datetime import datetime, timezone
from typing import Any

from copilot.db import repository as repo

ROLES = ("agent", "admin")
ITERATIONS = 240_000
MIN_PASSWORD_LENGTH = 8
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _ensure_table() -> None:
    with repo._connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS agents (
                email TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('agent', 'admin')),
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                iterations INTEGER NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                last_login_at TEXT
            )
            """
        )


def _hash(password: str, salt: str, iterations: int = ITERATIONS) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations).hex()


def _public(row: Any) -> dict[str, Any]:
    return {"email": row["email"], "name": row["name"], "role": row["role"], "active": bool(row["active"])}


def _validate(email: str, password: str | None, role: str | None) -> None:
    if not _EMAIL.match(email or ""):
        raise ValueError("Enter a valid email address.")
    if role is not None and role not in ROLES:
        raise ValueError(f"Role must be one of {ROLES}.")
    if password is not None and len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")


def create_user(email: str, name: str, password: str, role: str = "agent") -> dict[str, Any]:
    email = email.strip().lower()
    _validate(email, password, role)
    _ensure_table()
    salt = secrets.token_hex(16)
    try:
        with repo._connect() as connection:
            connection.execute(
                "INSERT INTO agents (email, name, role, password_hash, salt, iterations, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (email, name.strip() or email, role, _hash(password, salt), salt, ITERATIONS,
                 datetime.now(timezone.utc).isoformat(timespec="seconds")),
            )
    except Exception as error:  # sqlite3.IntegrityError
        if "UNIQUE" in str(error) or "PRIMARY KEY" in str(error):
            raise ValueError(f"An account already exists for {email}.") from error
        raise
    return {"email": email, "name": name.strip() or email, "role": role, "active": True}


def set_password(email: str, password: str) -> None:
    email = email.strip().lower()
    _validate(email, password, None)
    _ensure_table()
    salt = secrets.token_hex(16)
    with repo._connect() as connection:
        updated = connection.execute(
            "UPDATE agents SET password_hash = ?, salt = ?, iterations = ? WHERE email = ?",
            (_hash(password, salt), salt, ITERATIONS, email),
        ).rowcount
    if not updated:
        raise ValueError(f"No account for {email}.")


def authenticate(email: str, password: str) -> dict[str, Any] | None:
    """Return the user when the credentials are valid, otherwise ``None``."""
    _ensure_table()
    email = (email or "").strip().lower()
    with repo._connect() as connection:
        row = connection.execute("SELECT * FROM agents WHERE email = ?", (email,)).fetchone()
    if row is None:
        _hash(password or "", secrets.token_hex(16))  # same cost as a real check (no user enumeration)
        return None
    if not row["active"]:
        return None
    candidate = _hash(password or "", row["salt"], int(row["iterations"]))
    if not hmac.compare_digest(candidate, row["password_hash"]):
        return None
    with repo._connect() as connection:
        connection.execute(
            "UPDATE agents SET last_login_at = ? WHERE email = ?",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), email),
        )
    return _public(row)


def list_users() -> list[dict[str, Any]]:
    _ensure_table()
    with repo._connect() as connection:
        rows = connection.execute("SELECT * FROM agents ORDER BY role DESC, email").fetchall()
    return [_public(row) for row in rows]


def has_users() -> bool:
    return bool(list_users())


def set_active(email: str, active: bool) -> None:
    _ensure_table()
    with repo._connect() as connection:
        connection.execute("UPDATE agents SET active = ? WHERE email = ?", (int(active), email.strip().lower()))


# --------------------------------------------------------------------------- CLI


def _read_password(args: argparse.Namespace) -> str:
    env_value = os.environ.get(args.password_env) if args.password_env else None
    if env_value:
        return env_value
    first = getpass.getpass("Password: ")
    if first != getpass.getpass("Repeat password: "):
        raise SystemExit("Passwords do not match.")
    return first


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="create an account")
    add.add_argument("--email", required=True)
    add.add_argument("--name", default="")
    add.add_argument("--role", choices=ROLES, default="agent")
    add.add_argument("--password-env", help="read the password from this environment variable")
    passwd = sub.add_parser("passwd", help="change a password")
    passwd.add_argument("--email", required=True)
    passwd.add_argument("--password-env")
    for name in ("disable", "enable"):
        sub.add_parser(name).add_argument("--email", required=True)
    sub.add_parser("list", help="list accounts")
    args = parser.parse_args()
    try:
        if args.command == "add":
            user = create_user(args.email, args.name, _read_password(args), args.role)
            print(f"Created {user['role']} account {user['email']}.")
        elif args.command == "passwd":
            set_password(args.email, _read_password(args))
            print(f"Password updated for {args.email}.")
        elif args.command in {"disable", "enable"}:
            set_active(args.email, args.command == "enable")
            print(f"{args.email} {args.command}d.")
        else:
            for user in list_users():
                state = "" if user["active"] else " (disabled)"
                print(f"{user['role']:6} {user['email']}  {user['name']}{state}")
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
