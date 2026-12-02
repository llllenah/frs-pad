"""Google OpenID Connect, потік коду авторизації для вебзастосунку."""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import secrets
import time
from dataclasses import dataclass, field
from urllib.parse import urlencode, urlsplit

import httpx
import jwt

CALLBACK_PATH = "/api/auth/google/callback"
FLOW_COOKIE = "frs_google_flow"
FLOW_TTL_S = 600
FLOW_AUDIENCE = "frs-google-oauth-flow"
GOOGLE_ISSUERS = {"accounts.google.com", "https://accounts.google.com"}
AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"

log = logging.getLogger(__name__)


class GoogleLoginDenied(Exception):
    """Google не підтвердив дійсний запит або придатний обліковий запис."""


@dataclass(frozen=True)
class GoogleLogin:
    """Параметри входу через Google OpenID Connect."""

    client_id: str
    client_secret: str = field(repr=False)
    redirect_uri: str

    @classmethod
    def from_env(cls) -> GoogleLogin | None:
        """Налаштування зі змінних GOOGLE_*; None, якщо вхід через Google не задано."""
        names = ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REDIRECT_URI")
        values = [os.environ.get(name, "").strip() for name in names]
        if not any(values):
            return None
        try:
            url = urlsplit(values[2])
            local_http = url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
            if (
                all(values)
                and url.hostname
                and url.port != 0
                and (url.scheme == "https" or local_http)
                and url.path == CALLBACK_PATH
                and not (url.username or url.password or url.query or url.fragment)
            ):
                return cls(*values)
        except ValueError:
            pass
        log.warning(
            "вхід через Google вимкнено: перевірте налаштування OAuth у змінних середовища"
        )
        return None

    def start(self, secret: str) -> tuple[str, str]:
        """Адреса переходу до Google і підписаний cookie зі state, nonce і PKCE."""
        state, nonce, verifier = (secrets.token_urlsafe(32) for _ in range(3))
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(
            b"="
        )
        query = urlencode(
            {
                "client_id": self.client_id,
                "redirect_uri": self.redirect_uri,
                "response_type": "code",
                "scope": "openid email",
                "state": state,
                "nonce": nonce,
                "code_challenge": challenge.decode(),
                "code_challenge_method": "S256",
            }
        )
        cookie = jwt.encode(
            {
                "state": state,
                "nonce": nonce,
                "verifier": verifier,
                "aud": FLOW_AUDIENCE,
                "exp": int(time.time()) + FLOW_TTL_S,
            },
            secret,
            algorithm="HS256",
        )
        return f"{AUTHORIZE_URL}?{query}", cookie

    def complete(self, cookie: str, state: str, code: str, secret: str) -> tuple[str, str]:
        """Обмінює код на ID-токен і повертає перевірені адресу пошти та sub."""
        try:
            flow = jwt.decode(
                cookie,
                secret,
                algorithms=["HS256"],
                audience=FLOW_AUDIENCE,
                options={"require": ["exp", "state", "nonce", "verifier"]},
            )
            if not secrets.compare_digest(state.encode(), flow["state"].encode()):
                raise GoogleLoginDenied
            with self._client() as client:
                response = client.post(
                    TOKEN_URL,
                    data={
                        "code": code,
                        "client_id": self.client_id,
                        "client_secret": self.client_secret,
                        "redirect_uri": self.redirect_uri,
                        "grant_type": "authorization_code",
                        "code_verifier": flow["verifier"],
                    },
                )
                response.raise_for_status()
                claims = self._verify_id_token(client, response.json()["id_token"])
            nonce = claims["nonce"]
            if not isinstance(nonce, str) or not secrets.compare_digest(
                nonce.encode(), flow["nonce"].encode()
            ):
                raise GoogleLoginDenied
            email, subject = claims["email"], claims["sub"]
            hosted_domain = claims.get("hd")
            if (
                claims.get("email_verified") is not True
                or not isinstance(email, str)
                or not (
                    email.lower().endswith("@gmail.com")
                    or (isinstance(hosted_domain, str) and hosted_domain)
                )
                or not isinstance(subject, str)
                or not subject
                or len(subject) > 255
            ):
                raise GoogleLoginDenied
            return email, subject
        except (ValueError, KeyError, TypeError, jwt.PyJWTError) as exc:
            raise GoogleLoginDenied from exc
        except httpx.HTTPStatusError as exc:
            if exc.request.url == TOKEN_URL and exc.response.status_code == 400:
                raise GoogleLoginDenied from exc
            raise

    def _client(self) -> httpx.Client:
        return httpx.Client(timeout=5, follow_redirects=False)

    def _verify_id_token(self, client: httpx.Client, token: str) -> dict:
        header = jwt.get_unverified_header(token)
        if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str):
            raise GoogleLoginDenied
        response = client.get(JWKS_URL)
        response.raise_for_status()
        key = next(
            (entry for entry in response.json()["keys"] if entry.get("kid") == header["kid"]), None
        )
        if key is None:
            raise GoogleLoginDenied
        claims = jwt.decode(
            token,
            jwt.PyJWK.from_dict(key, algorithm="RS256").key,
            algorithms=["RS256"],
            audience=self.client_id,
            options={
                "strict_aud": True,
                "require": ["iss", "aud", "sub", "exp", "iat", "nonce", "email", "email_verified"],
            },
        )
        if (
            claims["iss"] not in GOOGLE_ISSUERS
            or claims.get("azp", self.client_id) != self.client_id
        ):
            raise GoogleLoginDenied
        return claims
