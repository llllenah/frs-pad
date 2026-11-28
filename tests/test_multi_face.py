"""Кілька людей у кадрі.

- Верифікація стежить за заявленою особою, а не за найбільшим обличчям, і не перескакує
  на сусіда, поки обличчя заявленої особи закрите рукою.
- Точки Face Mesh беруться з обличчя заявленої особи.
- Еталон з камери не збирається з кадрів, де кілька облич.
- У моніторингу щойно впізнана особа, що на мить відвернулася, не стає «невідомою».
"""

import json

import numpy as np

from pad.detector import FaceBox
from pad.pipeline import FramePipeline
from pad.server import ENROLL_FRAMES, KNOWN_HOLD_S
from pad.verifier import ChallengeVerifier
from test_monitoring import monitor_client, people, send_frames, stranger
from test_server import FPS, frame_message, make_client, strict_json
from test_ux_monitor import kinds, start_monitor

E_LEFT = np.eye(128, dtype=np.float32)[0]
E_RIGHT = np.eye(128, dtype=np.float32)[1]


def face_box(x, y, w, h, score=0.99) -> FaceBox:
    five = np.array([[x + 0.3 * w, y + 0.4 * h], [x + 0.7 * w, y + 0.4 * h], [x + 0.5 * w, y + 0.6 * h],
                     [x + 0.35 * w, y + 0.8 * h], [x + 0.65 * w, y + 0.8 * h]], dtype=np.float32)
    return FaceBox(np.array([x, y, w, h], dtype=float), five, score)


class NoMesh(ChallengeVerifier):
    def detect_all(self, frame_bgr, hands=True, near=None):
        return None, []


def two_people_pipeline():
    """Ліва половина кадру світла (особа A), права темна (особа B, обличчя більше)."""
    det = type("Det", (), {"faces": [], "detect": lambda self, frame: list(self.faces)})()
    emb = type("Emb", (), {"input_size": 112,
                           "embed": lambda self, img: E_LEFT if img.mean() > 100 else E_RIGHT})()
    pipeline = FramePipeline(det, emb, NoMesh(), min_det_score=0.9)
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, :640] = 200
    frame[:, 640:] = 20
    return pipeline, det, frame


A = face_box(150, 200, 200, 240)
B = face_box(800, 150, 300, 360)


def test_session_follows_claimed_person_not_the_largest_face():
    pipeline, det, frame = two_people_pipeline()
    det.faces = [A, B]
    data, _ = pipeline.process(frame, 0.0)
    assert pipeline.last_box is B                         # без сеансу – найбільше обличчя
    data, _ = pipeline.process(frame, 0.1, target=E_LEFT)
    assert pipeline.last_box is A and np.allclose(data.embedding, E_LEFT)
    assert len(pipeline.last_faces) == 2                  # обидва обличчя з ембедингами для підписів


def test_covered_face_does_not_switch_to_neighbour():
    pipeline, det, frame = two_people_pipeline()
    det.faces = [A, B]
    pipeline.process(frame, 0.0, target=E_LEFT)
    det.faces = [B]                                       # обличчя A закрите рукою, детектор його не бачить
    data, _ = pipeline.process(frame, 0.1, target=E_LEFT)
    assert pipeline.last_box is None
    assert np.allclose(data.embedding, E_LEFT)            # останні відомі точки A, а не обличчя B
    moved = face_box(160, 205, 200, 240)
    det.faces = [moved, B]                                # A знову видно, трохи зсунулася
    pipeline.process(frame, 0.2, target=E_LEFT)
    assert pipeline.last_box is moved


def test_face_mesh_of_claimed_person():
    left = np.full((468, 2), (250.0, 320.0), np.float32)
    right = np.full((468, 2), (950.0, 330.0), np.float32)
    assert ChallengeVerifier.nearest_face([right, left], A.bbox) is left
    assert ChallengeVerifier.nearest_face([right, left], B.bbox) is right
    assert ChallengeVerifier.nearest_face([right, left], None) is right   # без рамки – як раніше
    assert ChallengeVerifier.nearest_face([], A.bbox) is None


def test_camera_enroll_skips_frames_with_several_faces(tmp_path):
    client, service = make_client(tmp_path)
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps({"cmd": "enroll", "person_id": "P07"}))
        assert strict_json(ws.receive_text())["type"] == "enroll_started"
        service.pipeline.last_faces = [(A, E_LEFT), (B, E_RIGHT)]
        for i in range(ENROLL_FRAMES + 3):
            ws.send_bytes(frame_message(i / FPS))
            reply = strict_json(ws.receive_text())
            assert reply["enroll"]["done"] is False and "кілька облич" in reply["enroll"]["warning"]
        assert "P07" not in service.memory_enrolled
        service.pipeline.last_faces = []
        for i in range(ENROLL_FRAMES):
            ws.send_bytes(frame_message(1.0 + i / FPS))
            reply = strict_json(ws.receive_text())
    assert reply["enroll"]["ok"] is True and "P07" in service.memory_enrolled


def test_recognized_person_turning_away_is_not_an_unknown_alarm(tmp_path):
    client, service, scene = monitor_client(tmp_path)
    base, rng = people(1, seed=21)
    service.store_embedding("P01", base["P01"])
    with client.websocket_connect("/ws/stream") as ws:
        start_monitor(ws)
        scene.embeddings = [base["P01"]]
        send_frames(ws, 3, 1.0)
        # поворот голови: на тому самому місці подібність падає нижче порогу
        scene.embeddings = [stranger(base, rng)]
        mon = send_frames(ws, 5, 1.2)[-1]["monitor"]
        assert mon["faces"][0]["known"] is True and mon["faces"][0]["person_id"] == "P01"
        assert mon["alert"] is None
        assert kinds(client) == ["known"]
        # збігу немає довше за KNOWN_HOLD_S – це вже невідоме обличчя
        send_frames(ws, 5, 1.4 + KNOWN_HOLD_S + 0.5)
    assert kinds(client) == ["known", "unknown"]
