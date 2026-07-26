"""Yahoo OAuth2.

Yahoo issues a short-lived access token (one hour) and a long-lived refresh
token. The refresh token is the credential worth protecting: it lives in `.env`
locally and in the Union secret store in production, and is exchanged for an
access token at the start of each run.

Getting the initial refresh token is a one-time interactive step —
`python scripts/yahoo_auth.py` walks through it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import httpx

from ff_agent.config import Secrets, get_secrets

logger = logging.getLogger(__name__)

AUTHORIZE_URL = "https://api.login.yahoo.com/oauth2/request_auth"
TOKEN_URL = "https://api.login.yahoo.com/oauth2/get_token"

#: Yahoo requires a redirect URI registered with the app. For a local,
#: single-user script this is the conventional choice.
DEFAULT_REDIRECT_URI = "https://localhost:8080"

#: Refresh a little early so a long task never trips over expiry mid-run.
EXPIRY_SKEW_SECONDS = 120

#: Fantasy Sports read scope.
#:
#: Yahoo's current "Create Application" form no longer lists Fantasy Sports under
#: API Permissions, so a freshly created app can authenticate successfully and
#: still be refused by the Fantasy endpoints with:
#:
#:     oauth_problem="additional_authorization_required"
#:
#: Requesting the scope explicitly at consent time is the fix. `fspt-r` is
#: read-only by construction — there is a `fspt-w` for write access that this
#: project has no reason to ever request.
FANTASY_READ_SCOPE = "fspt-r"


class YahooAuthError(RuntimeError):
    """Raised when a token cannot be obtained or refreshed."""


@dataclass
class AccessToken:
    value: str = field(repr=False)
    expires_at: float

    @property
    def is_expired(self) -> bool:
        return time.time() >= (self.expires_at - EXPIRY_SKEW_SECONDS)


class YahooAuth:
    """Holds credentials and vends a valid access token.

    One instance per client. Thread-safety is not a concern: the app is
    single-user and tasks are single-threaded.
    """

    def __init__(self, secrets: Secrets | None = None) -> None:
        self._secrets = secrets or get_secrets()
        self._token: AccessToken | None = None

        missing = self._secrets.missing(
            "yahoo_client_id", "yahoo_client_secret", "yahoo_refresh_token"
        )
        if missing:
            raise YahooAuthError(
                "Missing Yahoo credentials: "
                + ", ".join(m.upper() for m in missing)
                + ". Set them in .env locally (see .env.example) or as Union secrets. "
                "Run `python scripts/yahoo_auth.py` to mint a refresh token."
            )

    # -- public -------------------------------------------------------------
    async def access_token(self, http: httpx.AsyncClient) -> str:
        """Return a valid access token, refreshing if needed."""
        if self._token is None or self._token.is_expired:
            self._token = await self._refresh(http)
        return self._token.value

    def invalidate(self) -> None:
        """Force a refresh on the next call. Used after a 401."""
        self._token = None

    # -- internals ----------------------------------------------------------
    async def _refresh(self, http: httpx.AsyncClient) -> AccessToken:
        payload = {
            "grant_type": "refresh_token",
            "redirect_uri": DEFAULT_REDIRECT_URI,
            "refresh_token": self._secrets.yahoo_refresh_token.get_secret_value(),
            "client_id": self._secrets.yahoo_client_id.get_secret_value(),
            "client_secret": self._secrets.yahoo_client_secret.get_secret_value(),
        }
        try:
            response = await http.post(
                TOKEN_URL,
                data=payload,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
        except httpx.HTTPError as exc:
            raise YahooAuthError(f"Could not reach Yahoo's token endpoint: {exc}") from exc

        if response.status_code != 200:
            # Yahoo's error bodies are small and non-sensitive; include for triage.
            raise YahooAuthError(
                f"Yahoo token refresh failed ({response.status_code}): {response.text[:400]}. "
                "If this says invalid_grant, the refresh token has been revoked — "
                "re-run scripts/yahoo_auth.py."
            )

        body = response.json()
        token = body.get("access_token")
        if not token:
            raise YahooAuthError(f"Yahoo token response had no access_token: {body.keys()}")

        expires_in = float(body.get("expires_in", 3600))
        logger.debug("Refreshed Yahoo access token; valid for %ss", expires_in)
        return AccessToken(value=token, expires_at=time.time() + expires_in)


def build_authorize_url(
    client_id: str,
    redirect_uri: str = DEFAULT_REDIRECT_URI,
    *,
    scope: str | None = FANTASY_READ_SCOPE,
) -> str:
    """The consent URL for the one-time interactive authorization.

    `scope` defaults to Fantasy read access. Pass `scope=None` to omit it, which
    is worth trying if Yahoo rejects the scope outright — some apps are granted
    Fantasy access via their registered permissions instead.
    """
    from urllib.parse import urlencode

    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "language": "en-us",
    }
    if scope:
        params["scope"] = scope
    return f"{AUTHORIZE_URL}?{urlencode(params)}"


def exchange_code_for_tokens(
    client_id: str,
    client_secret: str,
    code: str,
    redirect_uri: str = DEFAULT_REDIRECT_URI,
) -> dict[str, str]:
    """Trade an authorization code for access + refresh tokens.

    Synchronous on purpose — it is only ever called from the interactive setup
    script, where async buys nothing.
    """
    response = httpx.post(
        TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "redirect_uri": redirect_uri,
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30.0,
    )
    if response.status_code != 200:
        raise YahooAuthError(
            f"Code exchange failed ({response.status_code}): {response.text[:400]}"
        )
    return response.json()
