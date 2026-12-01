"""Email-free local password reset for the Anvil-LLM admin account.

Run on the host (from the install directory):

    python3 -m backend.reset_password --username ADMIN --new-password '...'
    python3 -m backend.reset_password --disable-login
"""

from __future__ import annotations

import argparse
import sys

from backend.auth import (
    get_user_by_username,
    has_account,
    revoke_user_sessions,
    rotate_recovery_key,
    set_login_required,
    update_password,
    validate_password,
    init_auth_schema,
)
from backend.config import _init_schema, connect, ensure_layout


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reset the Anvil-LLM admin password or disable login on this host.",
    )
    parser.add_argument("--username", help="Admin username to reset.")
    parser.add_argument("--new-password", dest="new_password", help="New password for that account.")
    parser.add_argument(
        "--disable-login",
        action="store_true",
        help="Turn off Login Required so the dashboard is reachable on a trusted LAN.",
    )
    parser.add_argument(
        "--rotate-recovery-key",
        action="store_true",
        help="Issue a fresh recovery key even if the password is unchanged.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    ensure_layout()
    with connect() as conn:
        _init_schema(conn)
        init_auth_schema(conn)

    if args.disable_login:
        set_login_required(False)
        print("Login Required is now off. The dashboard is reachable without signing in.")
        if not args.username:
            return 0

    if not has_account():
        print("No admin account exists yet. Open Anvil-LLM and use Set up login.", file=sys.stderr)
        return 1

    if not args.username:
        print("Pass --username to reset a password, or --disable-login only.", file=sys.stderr)
        return 2

    user = get_user_by_username(args.username)
    if not user:
        print(f"No admin account named {args.username!r} was found.", file=sys.stderr)
        return 1

    if args.new_password:
        try:
            validate_password(args.new_password)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        update_password(user["id"], args.new_password)
        print(f"Password updated for {user['username']}.")

    if args.new_password or args.rotate_recovery_key:
        recovery = rotate_recovery_key(user["id"])
        revoke_user_sessions(user["id"])
        print("Previous sessions were signed out.")
        print("New one-time recovery key (save this now):")
        print(recovery)
        return 0

    if args.disable_login:
        return 0

    print("Nothing to do. Pass --new-password and/or --rotate-recovery-key.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
