#!/usr/bin/env python3
"""One-time interactive Yahoo OAuth setup.

Yahoo's refresh token is the long-lived credential this agent runs on, and
getting it requires a browser consent step that cannot be automated. Run this
once:

    python scripts/yahoo_auth.py

It prints the refresh token. Put it in `.env` locally and in a Union secret for
production. Re-run it only if the token is revoked (you will see `invalid_grant`
from Yahoo).

Prerequisite — register an app at https://developer.yahoo.com/apps/ with:
  * Application Type:  Web Application
  * Redirect URI:      https://localhost:8080
  * API Permissions:   Fantasy Sports → Read
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running this file directly from a clone without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ff_agent.data.yahoo.auth import (  # noqa: E402
    DEFAULT_REDIRECT_URI,
    FANTASY_READ_SCOPE,
    build_authorize_url,
    exchange_code_for_tokens,
)


def main() -> int:
    print("=" * 72)
    print("Yahoo Fantasy Sports — one-time authorization")
    print("=" * 72)
    print()
    print("Register an app first at https://developer.yahoo.com/apps/ with")
    print(f"  Redirect URI:     {DEFAULT_REDIRECT_URI}")
    print("  API Permissions:  Fantasy Sports -> Read")
    print()

    client_id = input("Client ID (Consumer Key): ").strip()
    if not client_id:
        print("Client ID is required.", file=sys.stderr)
        return 1

    client_secret = input("Client Secret (Consumer Secret): ").strip()
    if not client_secret:
        print("Client Secret is required.", file=sys.stderr)
        return 1

    # Yahoo's create-app form no longer offers a Fantasy Sports permission, so
    # request the read scope explicitly. `--no-scope` is the escape hatch if
    # Yahoo rejects it.
    scope = None if "--no-scope" in sys.argv else FANTASY_READ_SCOPE
    authorize_url = build_authorize_url(client_id, scope=scope)
    print()
    if scope:
        print(f"Requesting scope: {scope} (read-only Fantasy access)")
    else:
        print("Requesting no explicit scope (--no-scope)")
    print()
    print("Open this URL and approve access:")
    print()
    print(f"  {authorize_url}")
    print()
    print("Yahoo will redirect to a localhost URL that will not load — that is")
    print("expected. Copy the `code=` value out of your browser's address bar.")
    print()

    code = input("Authorization code: ").strip()
    if not code:
        print("Authorization code is required.", file=sys.stderr)
        return 1

    print()
    print("Exchanging code for tokens…")
    try:
        tokens = exchange_code_for_tokens(client_id, client_secret, code)
    except Exception as exc:  # noqa: BLE001 — this is a user-facing CLI
        print(f"\nFailed: {exc}", file=sys.stderr)
        print(
            "\nCommon causes: the code was already used (each is single-use — get a "
            "fresh one), or the redirect URI on the Yahoo app does not exactly match "
            f"{DEFAULT_REDIRECT_URI}.",
            file=sys.stderr,
        )
        return 1

    refresh_token = tokens.get("refresh_token")
    if not refresh_token:
        print(f"No refresh_token in the response. Got keys: {list(tokens)}", file=sys.stderr)
        return 1

    print()
    print("=" * 72)
    print("Success. Add these to your .env file (which is gitignored):")
    print("=" * 72)
    print()
    print(f"YAHOO_CLIENT_ID={client_id}")
    print(f"YAHOO_CLIENT_SECRET={client_secret}")
    print(f"YAHOO_REFRESH_TOKEN={refresh_token}")
    print()
    print("Then create the matching Union secrets for production:")
    print()
    print(f'  flyte create secret ff-yahoo-client-id     --value "{client_id}"')
    print('  flyte create secret ff-yahoo-client-secret  # omit --value to be prompted')
    print("  flyte create secret ff-yahoo-refresh-token  # omit --value to be prompted")
    print()
    print("Omitting --value keeps the secret out of your shell history — worth")
    print("doing for the secret and the refresh token.")
    print()
    print("Verify with:  python -m ff_agent.cli sync-league")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
