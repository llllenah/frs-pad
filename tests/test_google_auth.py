from __future__ import annotations

import base64
import hashlib
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from pad.auth import Auth, UserStore
from pad.google_auth import GoogleLogin
from pad.server import create_app


BASE_URL = "http://localhost:8000"
EMAIL = "operator@gmail.com"
CLIENT_ID = "test-client"


@pytest.fixture
def google_app(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", CLIENT_ID)
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "test-secret")
    monkeypatch.setenv("GOOGLE_REDIRECT_URI", f"{BASE_URL}/api/auth/google/callback")
    store = UserStore(tmp_path / "users.json", cost=4)
    store.create(EMAIL, "Example1", "operator")
    auth = Auth(store)
    return TestClient(create_app(None, auth=auth), base_url=BASE_URL), auth


def start(client):
    response = client.get("/api/auth/google/start", follow_redirects=False)
    assert response.status_code == 303
    assert "HttpOnly" in response.headers["set-cookie"]
    assert "SameSite=lax" in response.headers["set-cookie"]
    url = urlsplit(response.headers["location"])
    assert url.netloc == "accounts.google.com"
    return {key: value[0] for key, value in parse_qs(url.query).items()}


@pytest.fixture(scope="module")
def signing_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def mock_google(monkeypatch, key, request_fields, **changes):
    now = int(time.time())
    claims = dict(
        iss="https://accounts.google.com",
        aud=CLIENT_ID,
        sub="google-subject",
        iat=now,
        exp=now + 300,
        email=EMAIL,
        email_verified=True,
        nonce=request_fields["nonce"],
    )
    claims.update(changes)
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    jwk.update(kid="test-key", alg="RS256", use="sig")

    def provider(request):
        if request.url == "https://oauth2.googleapis.com/token":
            fields = parse_qs(request.content.decode())
            assert fields["code"] == ["example-code"]
            assert fields["redirect_uri"] == [f"{BASE_URL}/api/auth/google/callback"]
            verifier = fields["code_verifier"][0].encode()
            challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier).digest()).rstrip(b"=")
            assert challenge.decode() == request_fields["code_challenge"]
            token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "test-key"})
            return httpx.Response(200, json={"id_token": token})
        assert request.url == "https://www.googleapis.com/oauth2/v3/certs"
        return httpx.Response(200, json={"keys": [jwk]})

    monkeypatch.setattr(
        GoogleLogin, "_client", lambda self: httpx.Client(transport=httpx.MockTransport(provider))
    )


def callback(client, state):
    return client.get(
        "/api/auth/google/callback",
        params={"code": "example-code", "state": state},
        follow_redirects=False,
    )


def test_google_login_preserves_role_and_binds_subject(google_app, monkeypatch, signing_key):
    client, auth = google_app
    assert client.get("/api/auth/providers").json() == {"google": True}
    fields = start(client)
    mock_google(monkeypatch, signing_key, fields)
    response = callback(client, fields["state"])
    assert response.headers["location"] == "/"
    assert response.headers["cache-control"] == "no-store"
    cookie = next(
        cookie
        for cookie in response.headers.get_list("set-cookie")
        if cookie.startswith("frs_token=")
    )
    assert "SameSite=strict" in cookie and "HttpOnly" in cookie
    assert client.get("/api/auth/me").json()["user"]["role"] == "operator"
    assert client.get("/api/users").status_code == 403
    assert UserStore(auth.store.path, cost=4).get(EMAIL).google_sub == "google-subject"

    fields = start(client)
    mock_google(monkeypatch, signing_key, fields, sub="different-subject")
    assert callback(client, fields["state"]).headers["location"] == "/?auth_error=google_denied"


@pytest.mark.parametrize(
    "changes",
    [
        {"nonce": "wrong"},
        {"iss": "https://example.invalid"},
        {"aud": "other-client"},
        {"exp": 1},
        {"email": "unknown@gmail.com"},
        {"email": "operator@example.com"},
        {"email_verified": False},
        {"sub": None},
        {"azp": "other-client"},
    ],
)
def test_google_rejects_invalid_or_unregistered_identity(
    google_app, monkeypatch, signing_key, changes
):
    client, auth = google_app
    auth.store.create("operator@example.com", "Example1", "operator")
    fields = start(client)
    mock_google(monkeypatch, signing_key, fields, **changes)
    response = callback(client, fields["state"])
    assert response.headers["location"] == "/?auth_error=google_denied"
    assert client.get("/api/auth/me").status_code == 401


def test_google_rejects_disabled_user(google_app, monkeypatch, signing_key):
    client, auth = google_app
    auth.store.update(EMAIL, active=False)
    fields = start(client)
    mock_google(monkeypatch, signing_key, fields)
    assert callback(client, fields["state"]).headers["location"] == "/?auth_error=google_denied"
    assert client.get("/api/auth/me").status_code == 401


def test_google_rejects_missing_and_invalid_state_without_contacting_google(
    google_app, monkeypatch
):
    client, _ = google_app
    monkeypatch.setattr(
        GoogleLogin, "_client", lambda self: pytest.fail("contacted Google without valid state")
    )
    assert callback(client, "no-cookie").headers["location"] == "/?auth_error=google_denied"
    fields = start(client)
    assert callback(client, "wrong").headers["location"] == "/?auth_error=google_denied"
    assert callback(client, fields["state"]).headers["location"] == "/?auth_error=google_denied"


def test_google_requires_complete_config_and_canonical_origin(google_app, monkeypatch):
    client, auth = google_app
    assert client.get("/api/auth/providers", headers={"host": "127.0.0.1:8000"}).json() == {
        "google": False,
        "google_origin": BASE_URL,
    }
    monkeypatch.delenv("GOOGLE_CLIENT_SECRET")
    disabled = TestClient(create_app(None, auth=auth), base_url=BASE_URL)
    assert disabled.get("/api/auth/providers").json() == {"google": False}
    assert disabled.get("/api/auth/google/start", follow_redirects=False).headers["location"] == (
        "/?auth_error=google_unavailable"
    )


def test_google_uses_secure_host_cookie_on_https(google_app, monkeypatch):
    _, auth = google_app
    base = "https://pad.example.com"
    monkeypatch.setenv("GOOGLE_REDIRECT_URI", f"{base}/api/auth/google/callback")
    client = TestClient(create_app(None, auth=auth), base_url=base)
    response = client.get("/api/auth/google/start", follow_redirects=False)
    cookie = response.headers["set-cookie"]
    assert (
        cookie.startswith("__Host-frs_google_flow=") and "Path=/;" in cookie and "Secure" in cookie
    )


def test_google_respects_password_lockout(google_app, monkeypatch, signing_key):
    client, auth = google_app
    auth.locked_until[EMAIL] = auth.clock() + 600
    fields = start(client)
    mock_google(monkeypatch, signing_key, fields)
    assert callback(client, fields["state"]).headers["location"] == "/?auth_error=google_locked"
    assert client.get("/api/auth/me").status_code == 401


def test_google_cancelled_consent_clears_flow_cookie(google_app, monkeypatch):
    client, _ = google_app
    monkeypatch.setattr(
        GoogleLogin, "_client", lambda self: pytest.fail("contacted Google after cancel")
    )
    start(client)
    response = client.get(
        "/api/auth/google/callback", params={"error": "access_denied"}, follow_redirects=False
    )
    assert response.headers["location"] == "/?auth_error=google_cancelled"
    assert (
        'frs_google_flow=""' in response.headers["set-cookie"]
        or "Max-Age=0" in response.headers["set-cookie"]
    )
