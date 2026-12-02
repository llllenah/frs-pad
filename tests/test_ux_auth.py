"""Вхід, користувачі й налаштування з погляду інтерфейсу (гілка ux/auth).

- Адміністратор не може змінити власну роль (403), інший адміністратор – може.
- Пороги в /api/settings – лише числа строго між 0 і 1, з українським поясненням.
- /api/auth/providers з іншої адреси повідомляє, де працює вхід через Google.
"""

import pytest
from fastapi.testclient import TestClient

from pad.server import create_app

# auth, clock і google_app – фікстури pytest
from test_auth import ADMIN, OPERATOR, PASSWORD, auth, clock, login, make_app  # noqa: F401
from test_google_auth import BASE_URL, google_app  # noqa: F401 – фікстура
from test_server import make_client


# ----- власний обліковий запис -----


def test_admin_cannot_change_own_role(tmp_path, auth):
    client, _ = make_app(tmp_path, auth)
    login(client)
    auth.store.update(
        OPERATOR, role="admin"
    )  # інший адміністратор є, тож заборона – саме через «свою роль»
    r = client.patch(f"/api/users/{ADMIN}", json={"role": "operator"})
    assert r.status_code == 403
    assert "свою роль" in r.json()["detail"]
    assert auth.store.get(ADMIN).role == "admin"
    # та сама роль – не зміна; пароль собі змінити можна
    assert client.patch(f"/api/users/{ADMIN}", json={"role": "admin"}).status_code == 200
    assert (
        client.patch(f"/api/users/{ADMIN.upper()}", json={"role": "operator"}).status_code == 403
    )
    assert (
        client.patch(f"/api/users/{ADMIN}", json={"password": "Another-pass-2"}).status_code == 200
    )
    assert not any(
        e["action"] == "user.update" and e["changes"].get("role")
        for e in client.get("/api/audit").json()
    )


def test_other_admin_can_change_role(tmp_path, auth):
    client, _ = make_app(tmp_path, auth)
    auth.store.update(OPERATOR, role="admin")
    login(client, OPERATOR)
    assert (
        client.patch(f"/api/users/{ADMIN}", json={"role": "operator"}).json()["role"] == "operator"
    )


def test_admin_cannot_block_self_even_with_other_changes(tmp_path, auth):
    client, _ = make_app(tmp_path, auth)
    login(client)
    auth.store.update(OPERATOR, role="admin")
    assert (
        client.patch(
            f"/api/users/{ADMIN}", json={"active": False, "password": "Another-pass-2"}
        ).status_code
        == 409
    )
    assert auth.store.get(ADMIN).active
    assert auth.store.verify(ADMIN, PASSWORD) is not None


# ----- пороги -----


@pytest.mark.parametrize("value", [0, 0.0, 1, 1.0, -0.1, 1.5])
def test_threshold_out_of_range_is_rejected(tmp_path, value):
    client, service = make_client(tmp_path)
    for name, text in (
        ("recognition_threshold", "поріг розпізнавання"),
        ("pad_threshold", "поріг атаки"),
    ):
        r = client.put("/api/settings", json={name: value})
        assert r.status_code == 422
        assert r.json()["detail"] == f"{text} має бути більшим за 0 і меншим за 1"
    assert service.gallery.threshold == 0.5 and service.manager.settings.threshold == 0.5


def test_threshold_must_be_a_number(tmp_path):
    client, service = make_client(tmp_path)
    for body in (
        '{"pad_threshold": NaN}',
        '{"pad_threshold": Infinity}',
        '{"pad_threshold": "abc"}',
        '{"pad_threshold": ""}',
    ):
        r = client.put("/api/settings", content=body, headers={"Content-Type": "application/json"})
        assert r.status_code == 422, body
    assert service.manager.settings.threshold == 0.5
    # порожнє поле не перетворюється на 0: null означає «не змінювати»
    s = client.put(
        "/api/settings", json={"recognition_threshold": 0.61, "pad_threshold": None}
    ).json()
    assert s["recognition_threshold"] == pytest.approx(0.61) and s["pad_threshold"] == 0.5


def test_thresholds_inside_range_and_reset(tmp_path):
    client, _ = make_client(tmp_path)
    s = client.put(
        "/api/settings", json={"recognition_threshold": 0.01, "pad_threshold": 0.99}
    ).json()
    assert s["recognition_threshold"] == pytest.approx(0.01) and s[
        "pad_threshold"
    ] == pytest.approx(0.99)
    s = client.put("/api/settings", json={"reset": True}).json()
    assert s["recognition_threshold"] == 0.5 and s["pad_threshold"] == 0.5


def test_rejected_threshold_is_not_audited(tmp_path, auth):
    client, _ = make_app(tmp_path, auth)
    login(client)
    assert client.put("/api/settings", json={"pad_threshold": 0}).status_code == 422
    assert not any(e["action"] == "settings.update" for e in client.get("/api/audit").json())


# ----- адреса для входу через Google -----


def test_providers_point_to_google_origin(google_app):
    client, _ = google_app
    assert client.get("/api/auth/providers").json() == {"google": True}
    other = client.get("/api/auth/providers", headers={"host": "127.0.0.1:8000"}).json()
    assert other == {"google": False, "google_origin": BASE_URL}
    # з іншої адреси вхід через Google так само не починається
    start = client.get(
        "/api/auth/google/start", headers={"host": "127.0.0.1:8000"}, follow_redirects=False
    )
    assert start.headers["location"] == "/?auth_error=google_unavailable"


def test_providers_without_google(tmp_path, auth, monkeypatch):
    for name in ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REDIRECT_URI"):
        monkeypatch.delenv(name, raising=False)
    client = TestClient(create_app(None, auth=auth), base_url="http://127.0.0.1:8000")
    assert client.get("/api/auth/providers").json() == {"google": False}
