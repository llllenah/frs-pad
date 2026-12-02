"""Тести етапу UX (гілка ux/verify): верифікація, записи, перегляд сеансу.

Перевіряється серверна частина змін: один активний сеанс верифікації, причина
insufficient_data, однакове формулювання тайм-ауту, читабельні назви інструментів
і поля стану сеансу, потрібні інтерфейсу для опитування та попереджень.
"""

import os

import pytest

from pad.features import DriftFeatureExtractor, InsufficientDataError
from pad.review import build_meta
from pad.session import SessionManager, failure_text
from pad.structures import SessionState
from test_server import make_client, record_body, run_session
from test_session import Actor, ConstClassifier, run


# ----- один активний сеанс верифікації -----


def test_second_active_verify_session_is_rejected(tmp_path):
    client, _ = make_client(tmp_path)
    first = client.post("/api/sessions", json={"claimed_person_id": "P01"})
    assert first.status_code == 200
    second = client.post("/api/sessions", json={"claimed_person_id": "P01"})
    assert second.status_code == 409
    assert second.json()["detail"].startswith("Перевірка вже триває")
    # після зупинки першої нова перевірка запускається
    sid = first.json()["id"]
    assert client.post(f"/api/sessions/{sid}/cancel").json()["state"] == "cancelled"
    assert client.post("/api/sessions", json={"claimed_person_id": "P01"}).status_code == 200


def test_finished_verify_session_does_not_block_new_one(tmp_path):
    client, _ = make_client(tmp_path)
    sid = client.post("/api/sessions", json={"claimed_person_id": "P01"}).json()["id"]
    assert run_session(client, sid)[-1]["session"]["state"] == "bona_fide"
    assert client.post("/api/sessions", json={"claimed_person_id": "P01"}).status_code == 200


def test_expired_verify_session_does_not_block_new_one(tmp_path):
    """Сеанс без кадрів (браузер зник) завершується за граничною тривалістю і не блокує роботу."""
    client, service = make_client(tmp_path)
    service.trust_client_time = False
    now = 100.0
    service.clock = lambda: now
    old = client.post("/api/sessions", json={"claimed_person_id": "P01"}).json()
    now += 10.0
    assert client.post("/api/sessions", json={"claimed_person_id": "P01"}).status_code == 409
    now += 10.0
    assert client.post("/api/sessions", json={"claimed_person_id": "P01"}).status_code == 200
    final = client.get(f"/api/sessions/{old['id']}").json()
    assert final["state"] == "failed" and final["decision"]["explanation"]["reason"] == "timeout"


def test_recording_sessions_are_not_limited(tmp_path):
    client, _ = make_client(tmp_path, key=os.urandom(32))
    assert client.post("/api/sessions", json={"claimed_person_id": "P01"}).status_code == 200
    assert client.post("/api/sessions", json=record_body()).status_code == 200
    assert client.post("/api/sessions", json=record_body()).status_code == 200


# ----- опитування стану сеансу без кадрів -----


def test_polling_finalizes_stalled_session_with_unified_timeout_text(tmp_path):
    client, service = make_client(tmp_path)
    service.trust_client_time = False
    now = 100.0
    service.clock = lambda: now
    s = client.post("/api/sessions", json={"claimed_person_id": "P01"}).json()
    assert s["settings"]["session_timeout_s"] == 20.0
    assert s["settings"]["challenge_count"] == 3 and s["settings"]["hold_s"] == 0.5
    assert s["state_text"] == "Підготовка…"
    now += 20.0
    final = client.get(
        f"/api/sessions/{s['id']}"
    ).json()  # кадрів немає – рішення формує опитування
    assert final["state"] == "failed"
    assert (
        final["status"]["instruction"] == "Перевірку не завершено: вичерпано час перевірки (20 с)"
    )
    assert any(e.get("reason") == "timeout" for e in client.get("/api/incidents").json())


def test_final_instructions_use_plain_wording(tmp_path):
    client, _ = make_client(tmp_path, score=0.1)
    sid = client.post("/api/sessions", json={"claimed_person_id": "P01"}).json()["id"]
    final = run_session(client, sid)[-1]["session"]
    assert final["status"]["instruction"] == "Ознак підміни не виявлено"
    client2, _ = make_client(tmp_path / "b", score=0.9)
    sid = client2.post("/api/sessions", json={"claimed_person_id": "P01"}).json()["id"]
    final = run_session(client2, sid)[-1]["session"]
    assert final["status"]["instruction"] == "Виявлено ознаки підміни"


# ----- причина insufficient_data -----


class NoDataExtractor(DriftFeatureExtractor):
    def extract(self, session, challenge):
        raise InsufficientDataError("замало кадрів у вікні")


def test_insufficient_data_has_own_reason():
    manager = SessionManager(ConstClassifier(0.1), features=NoDataExtractor())
    s = run(manager, Actor())
    assert s.state == SessionState.FAILED and s.failure_reason == "insufficient_data"
    assert s.attempt_no == 3
    assert len(s.decision.explanation["attempts"]) == 3  # кожна спроба записана один раз
    assert s.decision.explanation["reason"] == "insufficient_data"
    assert manager.status(s)["instruction"] == (
        "Перевірку не завершено: недостатньо даних для рішення – повторіть перевірку"
    )


def test_not_performed_reason_kept():
    s = run(SessionManager(ConstClassifier(0.1)), Actor(perform=False))
    assert s.failure_reason == "not_performed" and len(s.decision.explanation["attempts"]) == 3


@pytest.mark.parametrize(
    "limit, text",
    [(20.0, "вичерпано час перевірки (20 с)"), (12.5, "вичерпано час перевірки (12,5 с)")],
)
def test_timeout_text_takes_limit_from_settings(limit, text):
    assert failure_text("timeout", limit) == text
    assert failure_text("unknown", limit) == ""


def test_review_note_for_failed_session_uses_same_wording():
    record = {
        "metadata": {},
        "settings": {"session_timeout_s": 20.0},
        "decision": {
            "decision": "failed",
            "score": None,
            "explanation": {
                "reason": "timeout",
                "attempts": [],
                "series": {"t": [], "s_ref": [], "s_enr": []},
            },
        },
    }
    meta = build_meta(record, [], uid="x", layout="live")
    assert meta["decision"]["note"] == "перевірку не завершено: вичерпано час перевірки (20 с)"


# ----- записи: назви інструментів -----


def test_swap_tool_labels_for_display_only(tmp_path):
    client, _ = make_client(tmp_path)
    cfg = client.get("/api/config").json()
    assert cfg["swap_tool_labels"]["inswapper_128_offline"] == "inswapper_128 (офлайн)"
    assert "inswapper_128_offline" not in cfg["swap_tools"]  # у формі не пропонується
    assert all(cfg["swap_tool_labels"][k] == v for k, v in cfg["swap_tools"].items())
