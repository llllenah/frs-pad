"""Тести виправлень UX моніторингу і бази осіб (гілка ux/monitor).

- Наявний псевдонім не перезаписується без явної згоди: фото – 409, камера – помилка
  з code «person_exists»; із replace=true еталон замінюється, заміна видна в аудиті.
- Присутність у моніторингу спільна для з'єднань: перепідключення браузера або повторна
  команда monitor не дає повторної події для тієї самої особи (event_gap_s не змінено).
- Кожне невідоме обличчя – окрема подія; те саме невідоме обличчя в наступних кадрах – ні.
"""

import json
import os

import numpy as np
import pytest

from pad.features import l2_normalize
from pad.server import ENROLL_FRAMES, box_iou
from pad.storage import load_embedding
from test_monitoring import monitor_client, people, send_frames, stranger
from test_server import FPS, PHOTO, frame_message, make_client, strict_json

IMAGE = {"Content-Type": "image/jpeg"}


# ----- повторне додавання наявного псевдоніма -----


def test_photo_for_existing_person_needs_replace(tmp_path):
    key = os.urandom(32)
    client, service = make_client(tmp_path, key=key)
    first = l2_normalize(np.arange(1, 129, dtype=np.float32))
    second = l2_normalize(np.arange(128, 0, -1, dtype=np.float32))
    service.pipeline.embed_image = lambda image: first
    assert client.post("/api/participants/P08/image", content=PHOTO, headers=IMAGE).json() == {
        "person_id": "P08",
        "stored": "encrypted",
    }

    service.pipeline.embed_image = lambda image: second
    r = client.post("/api/participants/P08/image", content=PHOTO, headers=IMAGE)
    assert r.status_code == 409 and "P08" in r.json()["detail"]
    path = tmp_path / "data" / "enrolled" / "P08.npy.enc"
    assert np.allclose(load_embedding(path, key), first)  # еталон не змінено
    assert np.allclose(service.memory_enrolled["P08"], first)

    r = client.post("/api/participants/P08/image?replace=true", content=PHOTO, headers=IMAGE)
    assert r.status_code == 200 and r.json() == {
        "person_id": "P08",
        "stored": "encrypted",
        "replaced": True,
    }
    assert np.allclose(load_embedding(path, key), second)


def test_photo_for_person_in_memory_only_also_conflicts(tmp_path):
    client, service = make_client(tmp_path)  # P01 – еталон лише в пам'яті сервера
    r = client.post("/api/participants/P01/image", content=PHOTO, headers=IMAGE)
    assert r.status_code == 409
    assert (
        client.post(
            "/api/participants/P01/image?replace=false", content=PHOTO, headers=IMAGE
        ).status_code
        == 409
    )


def test_camera_enroll_for_existing_person_needs_replace(tmp_path):
    client, service = make_client(tmp_path)
    before = service.memory_enrolled["P01"].copy()
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps({"cmd": "enroll", "person_id": "P01"}))
        r = strict_json(ws.receive_text())
        assert r["type"] == "error" and r["code"] == "person_exists" and r["person_id"] == "P01"
        # реєстрацію не розпочато: наступний кадр іде без кроку реєстрації
        ws.send_bytes(frame_message(0.0))
        assert "enroll" not in strict_json(ws.receive_text())
        assert np.allclose(service.memory_enrolled["P01"], before)

        ws.send_text(json.dumps({"cmd": "enroll", "person_id": "P01", "replace": True}))
        assert strict_json(ws.receive_text())["type"] == "enroll_started"
        for i in range(ENROLL_FRAMES):
            ws.send_bytes(frame_message(1.0 + i / FPS))
            reply = strict_json(ws.receive_text())
    assert reply["enroll"]["ok"] is True and reply["enroll"]["replaced"] is True


def test_camera_enroll_fails_if_person_added_meanwhile(tmp_path):
    client, service = make_client(tmp_path)
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps({"cmd": "enroll", "person_id": "P05"}))
        assert strict_json(ws.receive_text())["type"] == "enroll_started"
        service.memory_enrolled["P05"] = l2_normalize(
            np.ones(128)
        )  # наприклад, з фото в іншій вкладці
        for i in range(ENROLL_FRAMES):
            ws.send_bytes(frame_message(i / FPS))
            reply = strict_json(ws.receive_text())
    assert reply["enroll"]["done"] is True and reply["enroll"]["ok"] is False
    assert reply["enroll"]["code"] == "person_exists"
    assert np.allclose(service.memory_enrolled["P05"], l2_normalize(np.ones(128)))


def test_enroll_can_be_cancelled(tmp_path):
    client, service = make_client(tmp_path)
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps({"cmd": "enroll", "person_id": "P06"}))
        assert strict_json(ws.receive_text())["type"] == "enroll_started"
        ws.send_bytes(frame_message(0.0))
        assert strict_json(ws.receive_text())["enroll"]["done"] is False
        ws.send_text(json.dumps({"cmd": "enroll_cancel"}))
        assert strict_json(ws.receive_text())["type"] == "enroll_cancelled"
        ws.send_bytes(frame_message(0.1))
        assert "enroll" not in strict_json(ws.receive_text())
    assert "P06" not in service.memory_enrolled


# ----- моніторинг: присутність і невідомі обличчя -----


def kinds(client):
    return sorted(e["kind"] for e in client.get("/api/incidents").json())


def start_monitor(ws):
    ws.send_text(json.dumps({"cmd": "monitor", "on": True}))
    assert strict_json(ws.receive_text())["type"] == "monitor_started"


def test_presence_survives_reconnect_and_monitor_restart(tmp_path):
    client, service, scene = monitor_client(tmp_path, event_gap_s=10.0)
    base, rng = people(1, seed=11)
    service.store_embedding("P01", base["P01"])
    scene.embeddings = [base["P01"]]
    with client.websocket_connect("/ws/stream") as ws:
        start_monitor(ws)
        send_frames(ws, 3, 1.0)
        assert kinds(client) == ["known"]
        # оператор перейшов на іншу вкладку і повернувся: моніторинг перезапущено
        ws.send_text(json.dumps({"cmd": "monitor", "on": False}))
        strict_json(ws.receive_text())
        start_monitor(ws)
        send_frames(ws, 3, 3.0)
    # сторінку перезавантажено: нове з'єднання WebSocket, особа весь час у кадрі
    with client.websocket_connect("/ws/stream") as ws:
        start_monitor(ws)
        send_frames(ws, 3, 5.0)
        assert kinds(client) == ["known"]
        # особи не було довше за event_gap_s – нова подія
        send_frames(ws, 3, 30.0)
    assert kinds(client) == ["known", "known"]


def test_each_unknown_face_is_a_separate_event(tmp_path):
    client, service, scene = monitor_client(tmp_path)
    base, rng = people(2, seed=12)
    for pid, e in base.items():
        service.store_embedding(pid, e)
    a, b = stranger(base, rng), stranger(base, rng)
    scene.embeddings = [a, b]
    with client.websocket_connect("/ws/stream") as ws:
        start_monitor(ws)
        mon = send_frames(ws, 5, 1.0)[-1]["monitor"]
        assert mon["alert"]["count"] == 2
        assert kinds(client) == ["unknown", "unknown"]
        # ті самі двоє лишаються в кадрі (обличчя помінялися місцями) – нових подій немає
        scene.embeddings = [b, a]
        send_frames(ws, 5, 2.0)
        assert kinds(client) == ["unknown", "unknown"]
        # третє невідоме обличчя – ще одна подія
        scene.embeddings = [b, a, stranger(base, rng)]
        send_frames(ws, 3, 3.0)
    assert kinds(client) == ["unknown"] * 3


def test_same_unknown_face_with_new_embedding_but_same_place(tmp_path):
    """Ембединг того самого обличчя трохи змінюється між кадрами – рамка на місці, подія одна."""
    client, service, scene = monitor_client(tmp_path)
    base, rng = people(1, seed=13)
    service.store_embedding("P01", base["P01"])
    with client.websocket_connect("/ws/stream") as ws:
        start_monitor(ws)
        for i in range(6):
            scene.embeddings = [stranger(base, rng)]  # кожен кадр – інший вектор
            send_frames(ws, 1, 1.0 + i / 30)
    assert kinds(client) == ["unknown"]


def test_box_iou():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert box_iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50 / 150)
    assert box_iou([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0


# ----- зупинка моніторингу (ТЗ: запуск і зупинка моніторингу) -----


def test_monitor_view_has_stop_button(tmp_path):
    """На вкладці «Моніторинг» є кнопка «Зупинити»: вимикає джерело відео і розпізнавання."""
    client, _ = make_client(tmp_path)
    html = client.get("/").text
    assert 'id="m-stop"' in html and ">Зупинити</button>" in html
    js = client.get("/static/app.js").text
    assert "function stopMonitoring()" in js
    assert "$('#m-stop').addEventListener('click', stopMonitoring)" in js
    assert "$('#m-stop').hidden = !running" in js  # кнопку видно лише з активним джерелом
    body = js.split("function stopMonitoring()", 1)[1].split("\n}\n", 1)[0]
    assert "Cam.stop()" in body and "cmd: 'monitor', on: false" in body


def test_stopped_monitor_does_not_identify(tmp_path):
    """Після команди monitor off кадри не ідентифікуються і нових подій немає."""
    client, service, scene = monitor_client(tmp_path)
    base, rng = people(1, seed=12)
    service.store_embedding("P01", base["P01"])
    scene.embeddings = [stranger(base, rng)]
    with client.websocket_connect("/ws/stream") as ws:
        start_monitor(ws)
        ws.send_text(json.dumps({"cmd": "monitor", "on": False}))
        assert strict_json(ws.receive_text())["type"] == "monitor_stopped"
        for i in range(5):
            ws.send_bytes(frame_message(1.0 + i / FPS))
            assert "monitor" not in strict_json(ws.receive_text())
    assert kinds(client) == []
