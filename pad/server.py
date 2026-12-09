"""Веб-інтерфейс прототипу: бекенд FastAPI (REST + WebSocket) для екранних форм 4.7 і 4.8.

Браузер захоплює кадри вебкамери (getUserMedia), стискає їх у JPEG і надсилає
через WebSocket /ws/stream. Сервер обробляє кадр тим самим конвеєром, що й
scripts/demo.py (FramePipeline -> SessionManager), і повертає ключові точки,
стан сеансу, ряди s_ref(t), s_enr(t), ознаки, оцінку і рішення. Записи набору
даних (форма 4.8) зберігаються лише зашифрованими (pad/storage.py, FR-65) у
тому самому форматі, що й записи scripts/record_session.py. У режимі моніторингу
той самий потік кадрів іде на ідентифікацію 1:N (pad/identify.py): кожне обличчя
кадру порівнюється з еталонами всіх зареєстрованих осіб.

REST:
    GET  /api/config                     параметри модуля, типи викликів, стан ключа
    GET  /api/participants               псевдоніми із зареєстрованим еталоном
    POST /api/participants/{id}/image    еталон з фотографії (тіло запиту – JPEG, PNG або BMP);
                                         наявний еталон – 409, замінити – ?replace=true
    POST /api/sessions                   новий сеанс верифікації або запису
    GET  /api/sessions/{id}              стан сеансу
    POST /api/sessions/{id}/cancel       перервати сеанс
    GET  /api/recordings                 записані сеанси і підсумок набору даних
    POST /api/recordings/{name}/review   позначка «розмічено» або «очікує перевірки»
    GET  /api/stats                      FPS, час етапів і затримка рішень
    GET  /api/monitor                    база еталонів для моніторингу і журнал подій
    GET  /api/persons                    база осіб: псевдонім, зберігання, дата реєстрації
    DELETE /api/persons/{id}             видалити еталон особи (файл .npy.enc і пам'ять)
    GET  /api/dashboard                  події за сьогодні, останні інциденти, FPS, кількість осіб
    GET  /api/settings, PUT /api/settings  параметри; пороги змінюються лише в пам'яті
    GET  /api/incidents                  журнал інцидентів (моніторинг і результати перевірок)
    GET  /api/incidents/{id}/snapshot.jpg  знімок обличчя в момент події (лише в пам'яті сервера)
    GET  /api/review/{uid}               перегляд сеансу: ряди, виклики, рішення, мітки часу кадрів
    GET  /api/review/{uid}/frame/{i}.jpg кадр i сеансу (відео розшифровується лише в пам'яті)
    POST /api/auth/login, POST /api/auth/logout, GET /api/auth/me
                                         вхід, вихід, поточний користувач
    GET /api/auth/providers, /api/auth/google/start і /api/auth/google/callback   вхід через Google
    GET  /api/users, POST /api/users, PATCH /api/users/{email}      облікові записи (адміністратор)
    GET  /api/audit                      журнал аудиту змін (адміністратор)
Усі /api/* і /ws/stream, крім входу, виходу й переліку способів входу, потребують JWT
(cookie або Authorization: Bearer);
зміна бази осіб, налаштувань і облікових записів – лише для адміністратора; запис і перегляд
набору даних – для адміністратора і дослідника, якому решта API недоступна (role_allows).
WebSocket /ws/stream:
    текст {"cmd": "attach", "session_id": 1} – наступні кадри йдуть у сеанс;
    текст {"cmd": "enroll", "person_id": "P01"} – реєстрація еталона за 30 кадрами
        (наявний псевдонім – помилка з code «person_exists», замінити – "replace": true),
        {"cmd": "enroll_cancel"} – перервати реєстрацію;
    текст {"cmd": "monitor", "on": true} – наступні кадри йдуть на ідентифікацію 1:N
        (база еталонів перечитується), {"cmd": "monitor", "on": false} – вимкнути;
    двійкове повідомлення – 8 байт часу кадру (float64, little-endian, с) і JPEG.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import re
import struct
import threading
import time
from urllib.parse import urlsplit
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import cv2
import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .app import STATE_TEXT, RunStats, _json_default
from .auth import ROLE_TEXT, Auth, AuthError, User, utc_expiry
from .classifiers import session_score
from .features import FEATURE_NAMES
from .google_auth import CALLBACK_PATH, FLOW_COOKIE, FLOW_TTL_S, GoogleLogin, GoogleLoginDenied
from .identify import FaceGallery, MonitorSettings
from .detector import box_iou
from .pipeline import enroll_embedding
from .review import (
    REVIEW_WIDTH,
    UID_RE,
    ReviewData,
    ReviewError,
    SessionRef,
    build_meta,
    encode_frame,
    find_sessions,
    prepare,
)
from .session import SessionManager, VerificationSession
from .settings import CHALLENGE_TYPES, PadSettings
from .storage import (
    SUFFIX,
    DecryptionError,
    encrypt_file,
    find_embedding,
    load_embedding,
    read_json_encrypted,
    save_embedding,
    write_encrypted,
)
from .structures import SessionState

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent / "web"

#: Псевдонім учасника або цільового обличчя; входить в імена файлів, тому без «/», «.» тощо.
PSEUDONYM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")

#: Скільки кадрів збирається для еталона заявленої особи (як клавіша E у demo.py).
ENROLL_FRAMES = 30

#: Скільки сеансів тримати в пам'яті; старі завершені видаляються.
MAX_SESSIONS = 50

PROTOCOL = "DS-PILOT-01"

CHALLENGE_LABELS = {
    "cover_left": ("Закрити ліву половину обличчя долонею", "ЛП"),
    "cover_right": ("Закрити праву половину обличчя долонею", "ПП"),
    "cover_mouth": ("Закрити рот і підборіддя долонею", "Р"),
    "turn_head": ("Поворот голови вліво / вправо ≥ 30°", "ПГ"),
    "hand_swipe": ("Провести рукою перед обличчям", "ПР"),
}

SWAP_TOOLS = {"deep_live_cam": "Deep-Live-Cam", "deepfacelive": "DeepFaceLive", "other": "Інший"}

#: Назви інструментів для списку записів і перегляду: інструменти форми та ті, що трапляються лише
#: в імпортованих записах (у формі їх не обирають, збережені дані не змінюються).
SWAP_TOOL_LABELS = {**SWAP_TOOLS, "inswapper_128_offline": "inswapper_128 (офлайн)"}

#: Стан сеансу для веб-інтерфейсу звичайними словами (STATE_TEXT з pad/app.py – для DemoApp).
WEB_STATE_TEXT = {
    "created": "Підготовка…",
    "reference": "Підготовка…",
    "generating": "Підготовка…",
    "challenge": "Виконання дії",
    "verifying": "Аналіз…",
    "features": "Аналіз…",
    "classifying": "Аналіз…",
    "bona_fide": "ознак підміни не виявлено",
    "attack": "виявлено ознаки підміни",
    "failed": "перевірку не завершено",
    "cancelled": "перевірку зупинено",
}

LIGHTING = {
    "normal": "Нормальне (≈300 лк)",
    "low": "Слабке (≈50 лк)",
    "bright": "Яскраве (≈1000 лк)",
    "backlight": "Контрове (світло ззаду)",
}

DECISION_STATES = {"bona_fide", "attack", "failed"}

#: Скільки секунд після останнього кадру з невідомою особою тримати сповіщення (щоб не блимало).
ALERT_HOLD_S = 2.0

#: Скільки секунд після впізнавання особа лишається «своєю», навіть якщо на мить відвернулася
#: і подібність упала нижче порогу (рамка на тому самому місці): без хибної тривоги
#: «Невідома особа».
KNOWN_HOLD_S = 2.0
KNOWN_HOLD_IOU = 0.3

#: Скільки останніх подій журналу моніторингу надсилати з кожним кадром.
EVENTS_IN_FRAME = 12

#: Невідоме обличчя вважається тим самим, що й у попередніх кадрах, якщо рамки перекриваються
#: щонайменше на стільки (IoU) або ембединги подібні не менше за поріг розпізнавання.
UNKNOWN_TRACK_IOU = 0.3

#: Знімки облич для журналу інцидентів: скільки останніх тримати (лише в пам'яті)
#: і висота, пікселів.
MAX_SNAPSHOTS = 50
SNAPSHOT_HEIGHT = 112

#: Кадри сеансів верифікації для перегляду: скільки останніх сеансів тримати в пам'яті,
#: найменший інтервал між збереженими кадрами (≈ 20 кадрів/с) і найбільше кадрів на сеанс.
MEMORY_REVIEWS = 5
REVIEW_FRAME_GAP_S = 0.05
REVIEW_MAX_FRAMES = 1200

#: Скільки підготовлених записів (кадри JPEG) тримати в кеші перегляду.
REVIEW_CACHE = 4

#: Відповіді з біометричними даними браузер не повинен зберігати у своєму кеші на диску.
NO_STORE = {"Cache-Control": "no-store"}


# ----- запити REST -----


class Scenario(BaseModel):
    """Сценарій викликів сеансу запису (набір типів, кількість, тривалість)."""

    challenge_types: list[str] = Field(default_factory=lambda: list(CHALLENGE_TYPES))
    challenge_count: int = 3
    duration_s: float = 5.0


class RecordingMeta(BaseModel):
    """Параметри сеансу запису з форми 4.8."""

    participant: str
    consent: bool = False
    consent_ref: str = ""
    presentation_type: Literal["bona_fide", "attack"]
    swap_tool: str = ""
    target_face: str = ""
    lighting: str = "normal"
    webcam: str = ""
    source: str = ""
    scenario: Scenario = Field(default_factory=Scenario)


class SessionRequest(BaseModel):
    """Новий сеанс: верифікація (форма 4.7) або запис для набору даних (форма 4.8)."""

    claimed_person_id: str = ""
    operator_id: str = "operator"
    mode: Literal["verify", "record"] = "verify"
    origin: Literal["", "monitor"] = ""  # «monitor» – перевірку запущено з вкладки «Моніторинг»
    recording: RecordingMeta | None = None


class ReviewRequest(BaseModel):
    """Розмітка запису: оператор перевірив виклики і мітки сеансу."""

    reviewed: bool = True
    note: str = Field("", max_length=500)


class LoginRequest(BaseModel):
    """Вхід до системи; remember – зберегти сесію після закриття браузера (до 24 год)."""

    email: str = Field(max_length=254)
    password: str = Field(max_length=200)
    remember: bool = False


class UserCreateRequest(BaseModel):
    """Тіло запиту на створення облікового запису."""

    email: str = Field(max_length=254)
    password: str = Field(max_length=200)
    role: Literal["admin", "operator", "researcher"] = "operator"


class UserUpdateRequest(BaseModel):
    """Тіло запиту на зміну ролі, стану або пароля."""

    role: Literal["admin", "operator", "researcher"] | None = None
    active: bool | None = None
    password: str | None = Field(None, max_length=200)


class SettingsRequest(BaseModel):
    """Пороги, які можна змінити з вкладки «Налаштування» (лише в пам'яті до перезапуску).

    Межі (строго між 0 і 1) перевіряє check_thresholds(), щоб відповідь мала зрозуміле
    повідомлення: поріг 0 або 1 вимикає рішення (усі сеанси – атака, жодного збігу з базою).
    """

    recognition_threshold: float | None = None
    pad_threshold: float | None = None
    reset: bool = False


THRESHOLD_TEXT = {"recognition_threshold": "поріг розпізнавання", "pad_threshold": "поріг атаки"}


def check_thresholds(req: SettingsRequest) -> None:
    """Пороги – числа строго між 0 і 1 (NaN і нескінченність не проходять порівняння)."""
    for name, text in THRESHOLD_TEXT.items():
        value = getattr(req, name)
        if value is not None and not 0.0 < value < 1.0:
            raise HTTPException(422, f"{text} має бути більшим за 0 і меншим за 1")


# ----- запис сеансу -----


class SessionRecorder:
    """Пише кадри сеансу у video.mp4, після завершення шифрує відео і анотацію.

    Браузер надсилає кадри з нерівним інтервалом, тому частота кадрів відео
    оцінюється за мітками перших FPS_PROBE кадрів. Як і в DemoApp, кадр i
    відео відповідає мітці series.t[i] в анотації.
    """

    FPS_PROBE = 15
    MAX_FPS = 30.0  # відео набору даних – до 30 кадрів/с (ТЗ)

    def __init__(self, folder: Path, key: bytes):
        self.folder = folder
        self.key = key
        self.writer: cv2.VideoWriter | None = None
        self.size: tuple[int, int] | None = None
        self.fps: float | None = None
        self._buffer: list[tuple[float, np.ndarray]] = []

    def write(self, frame: np.ndarray, t: float) -> None:
        """Додає кадр сеансу у відео (перші кадри – у буфер для оцінки FPS)."""
        if self.writer is None:
            self._buffer.append((t, frame))
            if len(self._buffer) >= self.FPS_PROBE:
                self._open()
            return
        self._write(frame)

    def _write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self.writer.write(frame)

    def _open(self) -> None:
        ts = [t for t, _ in self._buffer]
        fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 30.0
        self.fps = float(np.clip(fps, 1.0, self.MAX_FPS))
        h, w = self._buffer[0][1].shape[:2]
        self.size = (w, h)
        self.writer = cv2.VideoWriter(
            str(self.folder / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size
        )
        for _, frame in self._buffer:
            self._write(frame)
        self._buffer = []

    def _close_video(self) -> None:
        if self.writer is None and self._buffer:
            self._open()
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        video = self.folder / "video.mp4"
        if video.exists():
            encrypt_file(video, self.key)

    def finish(self, record: dict) -> None:
        """Шифрує відео і записує анотацію session.json.enc."""
        self._close_video()
        data = json.dumps(record, ensure_ascii=False, indent=1, default=_json_default).encode(
            "utf-8"
        )
        write_encrypted(self.folder / "session.json", data, self.key)

    def abort(self) -> None:
        """Сеанс перервано: відео шифрується, анотація не створюється (як у DemoApp)."""
        self._close_video()


# ----- стан сервера -----


@dataclass
class LiveSession:
    """Сеанс, яким керує веб-інтерфейс."""

    manager: SessionManager
    session: VerificationSession
    mode: str
    code: str
    enrolled_source: str | None = None
    metadata: dict = field(default_factory=dict)
    recorder: SessionRecorder | None = None
    record_name: str | None = None
    cancelled: bool = False
    decision: dict | None = None
    final_frame_ms: float | None = None
    origin: str = ""
    snapshot: bytes | None = None  # обличчя на початку сеансу (для журналу)
    frames: list = field(default_factory=list)  # (час, JPEG) – кадри для перегляду сеансу
    marks: list = field(default_factory=list)  # точки обличчя, кистей і рамка кожного з цих кадрів


@dataclass
class StreamConnection:
    """Стан одного з'єднання WebSocket: прив'язаний сеанс, реєстрація еталона або моніторинг."""

    session_id: int | None = None
    enroll_id: str | None = None
    enroll_frames: list = field(default_factory=list)
    enroll_replace: bool = False  # адміністратор погодився замінити наявний еталон
    monitor: bool = False


def check_pseudonym(value: str, what: str) -> str:
    """Псевдонім без пробілів по краях; недопустимий – HTTP 422."""
    value = (value or "").strip()
    if not PSEUDONYM_RE.match(value):
        raise HTTPException(
            422,
            f"{what}: лише псевдонім з латинських літер, цифр, «-» і «_» "
            f"(наприклад, P01), до 32 символів",
        )
    return value


def challenge_code(ch: dict) -> str:
    """Скорочення виклику для таблиці записів: ЛП, ПП, Р, ПГ-Л, ПГ-П, ПР."""
    kind = ch.get("challenge_type") or ch.get("type")
    short = CHALLENGE_LABELS.get(kind, (kind, kind))[1]
    if kind == "turn_head" and ch.get("direction"):
        short += "-Л" if ch["direction"] == "left" else "-П"
    return short


def session_number(i: int) -> str:
    """Номер сеансу в бібліотеці записів: S-0001, S-0002, … (за часом запису)."""
    return f"S-{i:04d}"


def needs_hands(s: VerificationSession) -> bool:
    """Hands потрібен лише під час викликів з кистю (як DemoApp._needs_hands)."""
    if s.state not in (SessionState.GENERATING, SessionState.CHALLENGE):
        return False
    ch = s.current if s.state == SessionState.CHALLENGE else None
    return ch is None or ch.type != "turn_head"


def jsonable(obj):
    """Готує відповідь до JSON: numpy -> Python, NaN і нескінченності -> None."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, SessionState):
        return obj.value
    return obj


def _r(x, digits: int = 4):
    return None if x is None or not math.isfinite(x) else round(float(x), digits)


def cosine(a, b) -> float:
    """Косинусна подібність двох векторів (0, якщо розмірності різні)."""
    a, b = np.asarray(a, dtype=np.float32).ravel(), np.asarray(b, dtype=np.float32).ravel()
    if a.shape != b.shape:
        return 0.0
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / n if n > 0 else 0.0


def face_snapshot(frame: np.ndarray, bbox, height: int = SNAPSHOT_HEIGHT) -> bytes | None:
    """Знімок обличчя для журналу інцидентів: рамка [x, y, w, h] із запасом 25 %, JPEG."""
    x, y, w, h = (float(v) for v in bbox[:4])
    H, W = frame.shape[:2]
    mx, my = 0.25 * w, 0.25 * h
    x0, y0 = max(0, int(x - mx)), max(0, int(y - my))
    x1, y1 = min(W, int(x + w + mx)), min(H, int(y + h + my))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = frame[y0:y1, x0:x1]
    scale = height / crop.shape[0]
    crop = cv2.resize(
        crop, (max(1, round(crop.shape[1] * scale)), height), interpolation=cv2.INTER_AREA
    )
    ok, jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpeg.tobytes() if ok else None


def _stamp_of(name: str) -> str:
    """Час запису з імені теки <псевдонім>_<тип>_<РРРРММДД>_<ГГХХСС>[_n]."""
    m = re.search(r"_(\d{8}_\d{6})(?:_\d+)?$", name)
    return m.group(1) if m else ""


class PadService:
    """Спільний стан веб-інтерфейсу: конвеєр, сеанси, еталони, записи."""

    def __init__(
        self,
        pipeline,
        manager: SessionManager,
        data_dir: str | Path,
        key: bytes | None = None,
        monitoring: dict | MonitorSettings | None = None,
        classifier_path: str | Path | None = None,
    ):
        self.pipeline = pipeline
        self.manager = manager
        self.data_dir = Path(data_dir)
        self.enrolled_dir = self.data_dir / "enrolled"
        self.recordings_dir = self.data_dir / "recordings"
        self.key = key
        # Час кадру відлічує сервер: мітці з браузера довіряти не можна, бо нею можна розтягнути
        # обмеження тривалості виклику і сеансу. trust_client_time = True – лише для тестів і
        # відтворення записаних послідовностей, де час задає джерело кадрів.
        self.trust_client_time = False
        self.clock = time.monotonic
        self.classifier_path = str(classifier_path) if classifier_path else None
        self.memory_enrolled: dict[str, np.ndarray] = {}
        self.memory_times: dict[str, str] = {}  # коли еталон зареєстровано через сервер
        self.day_counts: dict[str, dict[str, int]] = {}  # лічильники подій за днями (для дашборду)
        self.last_frame_at: float | None = None  # час останнього кадру з браузера (time.time)
        # Моніторинг: хто зараз у кадрі – для кожної особи (і кожного невідомого обличчя)
        # кадрів поспіль,
        # час останнього кадру, чи є подія. Стан спільний для всіх з'єднань: після перепідключення
        # браузера або повернення на вкладку «Моніторинг» та сама особа не дає нової події.
        self.presence: dict = {}
        self.known_boxes: dict[
            str, tuple[float, np.ndarray]
        ] = {}  # особа -> (час, рамка) останнього збігу
        self._unknown_ids = itertools.count(1)
        self.unknown_seen: dict = {
            "count": 0,
            "similarity": None,
        }  # останні невідомі обличчя (сповіщення)
        self.started_at = datetime.now()
        self.sessions: dict[int, LiveSession] = {}
        self.stats = RunStats()
        self.monitor = (
            monitoring
            if isinstance(monitoring, MonitorSettings)
            else MonitorSettings.from_dict(monitoring)
        )
        self.gallery = FaceGallery(self.monitor.threshold)
        self.gallery_locked: list[str] = []
        # пороги з конфігурації: до них повертає кнопка «Скинути» у вкладці «Налаштування»
        self.config_thresholds = {
            "recognition_threshold": self.monitor.threshold,
            "pad_threshold": self.manager.settings.threshold,
        }
        self.events: deque = deque(maxlen=self.monitor.max_events)
        self.incident_log = self.data_dir / "incidents.jsonl"
        self._event_ids = itertools.count(self._restore_events() + 1)
        # журнал інцидентів: знімки облич лише в пам'яті сервера, останні MAX_SNAPSHOTS
        self.snapshots: OrderedDict[int, bytes] = OrderedDict()
        # перегляд сеансів: завершені сеанси верифікації з кадрами в пам'яті і підготовлені записи
        self.memory_reviews: OrderedDict[str, LiveSession] = OrderedDict()
        self.review_cache: OrderedDict[str, ReviewData] = OrderedDict()
        self.review_lock = threading.Lock()
        # MediaPipe і SessionManager не розраховані на паралельні виклики:
        # кадри обробляються по одному
        self.lock = threading.RLock()

    # ----- довідкові дані -----

    def config(self) -> dict:
        """Параметри модуля, типи викликів і довідники для інтерфейсу."""
        clf = self.manager.classifier
        return {
            "settings": self.manager.settings.to_dict(),
            "challenge_types": [
                {"id": k, "label": CHALLENGE_LABELS[k][0], "short": CHALLENGE_LABELS[k][1]}
                for k in CHALLENGE_TYPES
            ],
            "feature_names": FEATURE_NAMES,
            "detector": getattr(self.pipeline.detector, "name", "?"),
            "embedder": getattr(self.pipeline.embedder, "name", "?"),
            "classifier": getattr(clf, "version", "unknown"),
            "encryption": {"algorithm": "AES-256-GCM", "key_set": self.key is not None},
            "protocol": PROTOCOL,
            "swap_tools": SWAP_TOOLS,
            "swap_tool_labels": SWAP_TOOL_LABELS,
            "lighting": LIGHTING,
            "enroll_frames": ENROLL_FRAMES,
            "monitoring": {**self.monitor.to_dict(), "backend": self.gallery.backend},
            # Псевдонім, чиї записи можна відкривати кнопками «Приклад» (лише обличчя автора
            # за його згодою); без змінної кнопки приховано, щоб не показувати інших учасників.
            "example_participant": os.environ.get("PAD_EXAMPLE_PARTICIPANT", "").strip() or None,
        }

    def participants(self) -> list[dict]:
        """Псевдоніми з еталоном і місце його зберігання."""
        found: dict[str, str] = {pid: "memory" for pid in self.memory_enrolled}
        if self.enrolled_dir.exists():
            for path in sorted(self.enrolled_dir.iterdir()):
                name = path.name
                if name.endswith(".npy" + SUFFIX):
                    found[name[: -len(".npy" + SUFFIX)]] = "encrypted"
                elif name.endswith(".npy"):
                    found.setdefault(name[:-4], "plain")
        return [
            {"id": pid, "stored": found[pid]} for pid in sorted(found) if PSEUDONYM_RE.match(pid)
        ]

    def load_enrolled(self, person_id: str) -> tuple[np.ndarray | None, str | None]:
        """Еталон заявленої особи: з пам'яті (реєстрація без ключа) або з data/enrolled."""
        if person_id in self.memory_enrolled:
            return self.memory_enrolled[person_id], "memory"
        path = find_embedding(self.enrolled_dir / f"{person_id}.npy")
        if path is None:
            return None, None
        if path.name.endswith(SUFFIX) and self.key is None:
            log.warning("еталон %s зашифровано, а PAD_DATASET_KEY не задано", person_id)
            return None, "locked"
        try:
            return load_embedding(path, self.key), "encrypted" if path.name.endswith(
                SUFFIX
            ) else "plain"
        except DecryptionError as exc:
            log.warning("еталон %s не розшифровано: %s", person_id, exc)
            return None, "locked"

    def store_embedding(self, person_id: str, emb: np.ndarray) -> str:
        """Зберігає еталон зашифрованим (якщо задано ключ), інакше лише в пам'яті."""
        self.memory_enrolled[person_id] = emb
        self.memory_times[person_id] = datetime.now().isoformat(timespec="seconds")
        self.gallery.add(person_id, emb)
        if self.key is None:
            return "memory"
        self.enrolled_dir.mkdir(parents=True, exist_ok=True)
        save_embedding(self.enrolled_dir / f"{person_id}.npy", emb, self.key)
        return "encrypted"

    # ----- база осіб (форма 4.3) -----

    def persons(self) -> dict:
        """Особи з еталоном: псевдонім, де зберігається, дата реєстрації, чи є в моніторингу."""
        rows = []
        for p in self.participants():
            pid, registered = p["id"], self.memory_times.get(p["id"])
            path = find_embedding(self.enrolled_dir / f"{pid}.npy")
            if path is not None:
                registered = datetime.fromtimestamp(path.stat().st_mtime).isoformat(
                    timespec="seconds"
                )
            stored = p["stored"]
            if stored == "encrypted" and not self._decryptable(path):
                stored = "locked"  # ключ не задано або інший: еталон не розшифровується
            rows.append({"id": pid, "stored": stored, "registered": registered})
        return {"persons": rows, "key_set": self.key is not None, "count": len(rows)}

    def _decryptable(self, path: Path) -> bool:
        if self.key is None:
            return False
        try:
            load_embedding(path, self.key)
            return True
        except DecryptionError:
            return False

    def delete_person(self, person_id: str) -> dict:
        """Видаляє еталон особи: файли з data/enrolled (.npy.enc і застарілий .npy) і пам'ять."""
        person_id = check_pseudonym(person_id, "псевдонім")
        with self.lock:
            files = [
                self.enrolled_dir / f"{person_id}.npy{SUFFIX}",
                self.enrolled_dir / f"{person_id}.npy",
            ]
            existed = [f for f in files if f.exists()]
            if not existed and person_id not in self.memory_enrolled:
                raise HTTPException(404, f"особу {person_id} не знайдено")
            for f in existed:
                f.unlink()
            self.memory_enrolled.pop(person_id, None)
            self.memory_times.pop(person_id, None)
            self.reload_gallery()
        log.info("еталон %s видалено (%d файл.)", person_id, len(existed))
        return {"person_id": person_id, "deleted_files": len(existed)}

    # ----- дашборд і налаштування -----

    def dashboard(self) -> dict:
        """Огляд для оператора: події за сьогодні, останні інциденти, FPS, кількість осіб."""
        today = datetime.now().strftime("%Y-%m-%d")
        counts = {k: 0 for k in ("known", "unknown", "pad_bona_fide", "pad_attack", "pad_failed")}
        counts.update(self.day_counts.get(today, {}))
        fresh = self.last_frame_at is not None and time.time() - self.last_frame_at < 3.0
        people = self.participants()
        return jsonable(
            {
                "date": today,
                "counts": counts,
                "incidents": [e for e in self.incidents() if e["level"] != "info"][:8],
                "fps": round(self.stats.fps(), 1) if fresh and self.stats.frames else None,
                "camera_active": fresh,
                "persons": len(people),
                "gallery": len(self.gallery),
                "key_set": self.key is not None,
                "started_at": self.started_at.isoformat(timespec="seconds"),
                "thresholds": {
                    "recognition": self.gallery.threshold,
                    "pad": self.manager.settings.threshold,
                },
            }
        )

    def settings_view(self) -> dict:
        """Поточні налаштування модуля і розпізнавання для вкладки «Налаштування»."""
        st = self.manager.settings
        clf = self.manager.classifier
        return jsonable(
            {
                "recognition_threshold": self.gallery.threshold,
                "pad_threshold": st.threshold,
                "config": self.config_thresholds,
                "challenge_count": st.challenge_count,
                "duration_s": st.duration_s,
                "challenge_types": [CHALLENGE_LABELS[k][0] for k in st.challenge_types],
                "challenge_types_short": [CHALLENGE_LABELS[k][1] for k in st.challenge_types],
                "max_retries": st.max_retries,
                "session_timeout_s": st.session_timeout_s,
                "classifier_file": self.classifier_path,
                "classifier_version": getattr(clf, "version", "unknown"),
                "detector": getattr(self.pipeline.detector, "name", "?"),
                "embedder": getattr(self.pipeline.embedder, "name", "?"),
                "search": self.gallery.backend,
                "confirm_frames": self.monitor.confirm_frames,
                "event_gap_s": self.monitor.event_gap_s,
                "encryption": {"algorithm": "AES-256-GCM", "key_set": self.key is not None},
                "data_dir": str(self.data_dir),
            }
        )

    def update_settings(self, req: SettingsRequest) -> dict:
        """Змінює пороги лише в пам'яті; після перезапуску діють значення з configs/pad.yaml."""
        with self.lock:
            rec = (
                self.config_thresholds["recognition_threshold"]
                if req.reset
                else req.recognition_threshold
            )
            pad = self.config_thresholds["pad_threshold"] if req.reset else req.pad_threshold
            if rec is not None:
                self.monitor.threshold = float(rec)
                self.gallery.threshold = float(rec)
            if pad is not None:
                self.manager.settings.threshold = float(pad)
            log.info(
                "пороги змінено в пам'яті: розпізнавання %s, атака %s",
                self.gallery.threshold,
                self.manager.settings.threshold,
            )
        return self.settings_view()

    def person_exists(self, person_id: str) -> bool:
        """Чи є в базі еталон з таким псевдонімом (у пам'яті або у файлі, навіть недоступний)."""
        return any(p["id"] == person_id for p in self.participants())

    def enroll_image(self, person_id: str, body: bytes, replace: bool = False) -> dict:
        """Еталон з фото; наявний замінюється лише з явною згодою (replace=True), інакше 409."""
        person_id = check_pseudonym(person_id, "псевдонім")
        if len(body) > MAX_BODY:
            raise HTTPException(413, "фото більше 10 МБ")
        img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if body else None
        if img is None:
            raise HTTPException(422, "очікується зображення JPEG, PNG або BMP")
        if min(img.shape[:2]) < MIN_IMAGE_SIDE:
            h, w = img.shape[:2]
            raise HTTPException(
                422,
                f"зображення {w}×{h} пікселів замале: потрібно не менше "
                f"{MIN_IMAGE_SIDE}×{MIN_IMAGE_SIDE} пікселів",
            )
        with self.lock:
            existed = self.person_exists(person_id)
            if existed and not replace:
                raise HTTPException(409, f"особа {person_id} уже є в базі; еталон не змінено")
            emb = self.pipeline.embed_image(img)
            if emb is None:
                raise HTTPException(422, "на фотографії обличчя не виявлено")
            stored = self.store_embedding(person_id, emb)
        result = {"person_id": person_id, "stored": stored}
        if existed:
            result["replaced"] = True
        return result

    # ----- сеанси -----

    def create_session(self, req: SessionRequest) -> dict:
        """Новий сеанс верифікації або запису набору даних."""
        manager = self.manager
        metadata: dict = {}
        if req.mode == "record":
            if req.recording is None:
                raise HTTPException(422, "для запису потрібні параметри сеансу (recording)")
            rec = req.recording
            participant = check_pseudonym(rec.participant, "учасник")
            if not rec.consent:
                raise HTTPException(422, "запис без письмової згоди учасника заборонено")
            if self.key is None:
                raise HTTPException(
                    409,
                    "записи зберігаються лише зашифрованими: задайте ключ у "
                    "PAD_DATASET_KEY і перезапустіть сервер",
                )
            attack = rec.presentation_type == "attack"
            if attack and not rec.swap_tool.strip():
                raise HTTPException(422, "для атаки вкажіть інструмент підміни")
            target = (
                check_pseudonym(rec.target_face, "цільове обличчя")
                if rec.target_face.strip()
                else ""
            )
            claimed = req.claimed_person_id.strip() or (
                target if attack and target else participant
            )
            sc = rec.scenario
            try:
                settings = PadSettings.from_dict(
                    {
                        **self.manager.settings.to_dict(),
                        "challenge_types": list(dict.fromkeys(sc.challenge_types)),
                        "challenge_count": sc.challenge_count,
                        "duration_s": sc.duration_s,
                    }
                )
            except (ValueError, TypeError) as exc:
                raise HTTPException(422, f"сценарій викликів: {exc}") from exc
            # окремий SessionManager зі сценарієм сеансу; лічильник ідентифікаторів спільний
            manager = SessionManager(
                self.manager.classifier,
                settings,
                verifier=self.manager.verifier,
                features=self.manager.features,
            )
            manager._ids = self.manager._ids
            metadata = {
                "participant": participant,
                "consent": True,
                "consent_ref": rec.consent_ref.strip(),
                "presentation_type": rec.presentation_type,
                "swap_tool": rec.swap_tool.strip() if attack else "",
                "target_face": target,
                "claimed_identity": claimed,
                "conditions": {
                    "lighting": rec.lighting,
                    "webcam": rec.webcam.strip(),
                    "source": rec.source.strip() or "browser",
                    "resolution": None,
                },
                "scenario": {
                    "challenge_types": settings.challenge_types,
                    "challenge_count": settings.challenge_count,
                    "duration_s": settings.duration_s,
                },
                "operator": req.operator_id,
                "interface": "web",
                "recorded_at": datetime.now().isoformat(timespec="seconds"),
            }
        claimed = check_pseudonym(
            metadata.get("claimed_identity") or req.claimed_person_id, "заявлена особа"
        )

        with self.lock:
            enrolled, source = self.load_enrolled(claimed)
            identity_threshold = None
            if req.mode == "verify":
                # верифікація 1:1 неможлива без еталона: інакше s_enr = s_ref і будь-яка жива
                # людина під незареєстрованим псевдонімом отримала б «справжнє подання»
                if source == "locked":
                    raise HTTPException(
                        409,
                        f"еталон {claimed} зашифровано: задайте PAD_DATASET_KEY "
                        "і перезапустіть сервер",
                    )
                if enrolled is None:
                    raise HTTPException(
                        404, f"особу {claimed} не зареєстровано: спершу додайте еталон"
                    )
                # камера і конвеєр одні на робоче місце: друга перевірка паралельно не запускається
                busy = self._active_verify()
                if busy is not None:
                    raise HTTPException(
                        409, "Перевірка вже триває – дочекайтеся результату або зупиніть її"
                    )
                identity_threshold = self.gallery.threshold
            s = manager.start_session(
                claimed,
                req.operator_id,
                enrolled,
                identity_threshold,
                t_created=None if self.trust_client_time else self.clock(),
            )
            code = f"{'VS' if req.mode == 'verify' else 'RS'}-{datetime.now():%Y-%m-%d}-{s.id:04d}"
            live = LiveSession(manager, s, req.mode, code, source, metadata, origin=req.origin)
            if req.mode == "record":
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                name = f"{metadata['participant']}_{metadata['presentation_type']}_{stamp}"
                folder, n = self.recordings_dir / name, 1
                while folder.exists():
                    n += 1
                    folder = self.recordings_dir / f"{name}_{n}"
                folder.mkdir(parents=True)
                live.recorder = SessionRecorder(folder, self.key)
                live.record_name = folder.name
            self.sessions[s.id] = live
            self._prune()
            log.info("сеанс %s (%s) для %s, еталон: %s", code, req.mode, claimed, source)
            return self.snapshot(live)

    def _active_verify(self) -> LiveSession | None:
        """Активний сеанс верифікації; сеанс, що вичерпав граничну тривалість, завершується."""
        now = None if self.trust_client_time else self.clock()
        for live in self.sessions.values():
            if live.mode != "verify" or live.cancelled or live.session.state.is_final:
                continue
            if (
                now is not None
                and live.decision is None
                and live.manager.expire(live.session, now)
            ):
                self._finish(live)
                continue
            return live
        return None

    def get(self, session_id: int) -> LiveSession:
        """Сеанс за ідентифікатором; невідомий – HTTP 404."""
        live = self.sessions.get(session_id)
        if live is None:
            raise HTTPException(404, f"сеанс {session_id} не знайдено")
        return live

    def cancel(self, session_id: int) -> dict:
        """Перериває сеанс і повертає його стан."""
        with self.lock:
            live = self.get(session_id)
            self._cancel(live)
            return self.snapshot(live)

    def _cancel(self, live: LiveSession) -> None:
        if live.session.state.is_final or live.cancelled:
            return
        live.cancelled = True
        live.frames, live.marks = [], []
        if live.mode == "verify":
            # журнал сеансу (ТЗ, п. 4.2.4.4) і для перерваного сеансу: виклики й ознаки до зупинки,
            # оцінки немає, рішення «cancelled» (перевірку перервано)
            s = live.session
            attempts = list(s.attempts)
            if s.challenges:
                attempts.append([ch.summary() for ch in s.challenges[: s.index + 1]])
            self._event(
                "pad",
                s.claimed_person_id,
                None,
                decision="cancelled",
                score=None,
                code=live.code,
                origin=live.origin,
                review=None,
                reason="cancelled",
                snapshot=live.snapshot,
                attempts=jsonable(attempts),
            )
            log.info("сеанс %s перервано до рішення", live.code)
        if live.recorder is not None:
            live.recorder.abort()
            live.recorder = None
            log.warning("сеанс %s перервано, зашифровано лише відео", live.code)

    def _prune(self) -> None:
        done = [
            sid for sid, lv in self.sessions.items() if lv.cancelled or lv.session.state.is_final
        ]
        for sid in done[: max(0, len(self.sessions) - MAX_SESSIONS)]:
            del self.sessions[sid]

    def _finish(self, live: LiveSession) -> None:
        """Рішення сформовано: затримка, журнал швидкодії, запис анотації (як DemoApp)."""
        s = live.session
        dec = s.decision.to_dict()
        t_last_end = max(
            (
                c["t_end"]
                for a in dec["explanation"]["attempts"]
                for c in a
                if c.get("t_end") is not None
            ),
            default=None,
        )
        latency = {
            "decision_compute_ms": s.decision_latency_ms,
            "final_frame_ms": live.final_frame_ms,
            "after_last_challenge_s": (s.last_t - t_last_end) if t_last_end is not None else None,
        }
        dec["explanation"]["latency"] = latency
        live.decision = dec
        self.stats.decisions.append(
            {
                "session_id": s.id,
                "decision": dec["decision"],
                "score": dec["score"],
                **latency,
                "duration_s": dec["explanation"]["duration_s"],
            }
        )
        log.info("сеанс %s: %s, оцінка %s", live.code, dec["decision"], dec["score"])
        if live.mode == "verify":
            # кадри сеансу лишаються в пам'яті для перегляду з журналу інцидентів
            review = None
            if live.frames:
                self.memory_reviews[live.code] = live
                while len(self.memory_reviews) > MEMORY_REVIEWS:
                    _, old = self.memory_reviews.popitem(last=False)
                    old.frames, old.marks = [], []
                review = live.code
            self._event(
                "pad",
                s.claimed_person_id,
                None,
                decision=dec["decision"],
                score=dec["score"],
                code=live.code,
                origin=live.origin,
                review=review,
                reason=dec["explanation"].get("reason"),
                snapshot=live.snapshot,
                # журнал сеансу (ТЗ, п. 4.2.4.4): типи і порядок викликів, результат перевірки,
                # ознаки
                attempts=jsonable(dec["explanation"]["attempts"]),
            )
        if live.recorder is not None:
            record = {
                "metadata": live.metadata,
                "settings": live.manager.settings.to_dict(),
                "embedder": getattr(self.pipeline.embedder, "name", "?"),
                "decision": dec,
                "annotation": {"reviewed": False},
            }
            live.recorder.finish(record)
            live.recorder = None
            log.info("запис збережено (AES-256-GCM): %s", live.record_name)

    def snapshot(self, live: LiveSession) -> dict:
        """Стан сеансу для екранних форм."""
        s, m = live.session, live.manager
        st = m.settings
        now = None
        if not self.trust_client_time and not live.cancelled:
            now = self.clock()  # сеанс без нових кадрів теж завершується за граничною тривалістю
            if live.decision is None and m.expire(s, now):
                self._finish(live)
        status = m.status(s, now if now is not None and not s.state.is_final else None)
        t0 = s.t_started or 0.0
        t, s_ref, s_enr = s.series_arrays()
        state = "cancelled" if live.cancelled else s.state.value

        done = [c for c in s.challenges if c.features is not None]
        scores: list[float] = []
        if done:
            try:
                scores = [
                    float(x)
                    for x in m.classifier.predict_batch(
                        np.stack([c.features.values for c in done])
                    )
                ]
            except Exception:  # оцінка лише для відображення, сеанс від неї не залежить
                log.exception("попередня оцінка не обчислена")
        challenges = []
        for i, c in enumerate(s.challenges):
            if c.t_end is not None:
                cstate = "done" if c.performed_at is not None else "failed"
            elif i == s.index and s.state == SessionState.CHALLENGE and not live.cancelled:
                cstate = "current"
            else:
                cstate = "pending"
            score = c.score if c.score is not None else (scores[i] if i < len(scores) else None)
            challenges.append(
                {
                    "type": c.type,
                    "instruction": c.instruction(),
                    "short": challenge_code(
                        {"type": c.type, "direction": getattr(c, "direction", None)}
                    ),
                    "state": cstate,
                    "score": score,
                    "progress": c.progress(),
                }
            )

        cur = s.current if s.state in (SessionState.CHALLENGE, SessionState.FEATURES) else None
        measure = dict(cur.measures[-1]) if cur is not None and cur.measures else None
        if measure is not None:
            measure["type"] = cur.type

        spans = []
        if s.decision is None:
            spans += [
                (c["t_start"] - t0, c["t_end"] - t0)
                for a in s.attempts
                for c in a
                if c.get("t_start") is not None and c.get("t_end") is not None
            ]
            spans += [
                (c.t_start - t0, (c.t_end if c.t_end is not None else s.last_t) - t0)
                for c in s.challenges
                if c.t_start is not None
            ]
        else:
            spans = [
                (c["t_start"] - t0, c["t_end"] - t0)
                for a in s.attempts
                for c in a
                if c.get("t_start") is not None and c.get("t_end") is not None
            ]

        decision = None
        if live.decision is not None:
            expl = {k: v for k, v in live.decision["explanation"].items() if k != "series"}
            decision = {
                **{k: v for k, v in live.decision.items() if k != "explanation"},
                "explanation": expl,
            }

        return jsonable(
            {
                "id": s.id,
                "code": live.code,
                "mode": live.mode,
                "origin": live.origin,
                "state": state,
                "state_text": WEB_STATE_TEXT.get(state) or STATE_TEXT.get(state, state),
                "claimed_person_id": s.claimed_person_id,
                "enrolled": live.enrolled_source,
                "status": status,
                "challenge_duration_s": cur.duration_s if cur is not None else st.duration_s,
                "challenges": challenges,
                "measure": measure,
                "features": done[-1].features.as_dict() if done else None,
                "features_challenge": done[-1].instruction() if done else None,
                "preliminary": (
                    {
                        "score": session_score(np.array(scores)),
                        "n": len(scores),
                        "count": len(s.challenges),
                    }
                    if scores and live.decision is None
                    else None
                ),
                "series": {
                    "t": [_r(v, 3) for v in t - t0],
                    "s_ref": [_r(v) for v in s_ref],
                    "s_enr": [_r(v) for v in s_enr],
                },
                "spans": spans,
                "settings": {
                    "threshold": st.threshold,
                    "before_s": st.before_s,
                    "after_s": st.after_s,
                    "min_coverage": st.min_coverage,
                    "min_yaw_deg": st.min_yaw_deg,
                    "min_shift": st.min_shift,
                    "hold_s": st.hold_s,
                    "challenge_count": st.challenge_count,
                    "session_timeout_s": st.session_timeout_s,
                },
                "decision": decision,
                "record_name": live.record_name,
            }
        )

    # ----- кадри і команди WebSocket -----

    def command(self, conn: StreamConnection, msg: dict) -> dict:
        """Виконує текстову команду WebSocket (attach, enroll, monitor тощо)."""
        cmd = msg.get("cmd")
        with self.lock:
            if cmd == "attach":
                try:
                    live = self.get(int(msg.get("session_id")))
                except (TypeError, ValueError, HTTPException):
                    return {"type": "error", "message": "сеанс не знайдено"}
                conn.session_id = live.session.id
                conn.enroll_id = None
                conn.monitor = False
                return {"type": "attached", "session": self.snapshot(live)}
            if cmd == "detach":
                conn.session_id = None
                return {"type": "detached"}
            if cmd == "enroll":
                try:
                    pid = check_pseudonym(str(msg.get("person_id", "")), "псевдонім")
                except HTTPException as exc:
                    return {"type": "error", "message": exc.detail}
                live = self.sessions.get(conn.session_id) if conn.session_id else None
                if live is not None and not live.cancelled and not live.session.state.is_final:
                    return {"type": "error", "message": "під час сеансу реєстрація недоступна"}
                replace = msg.get("replace") is True
                if not replace and self.person_exists(pid):
                    return {
                        "type": "error",
                        "code": "person_exists",
                        "person_id": pid,
                        "message": f"особа {pid} уже є в базі; еталон не змінено",
                    }
                conn.session_id = None
                conn.monitor = False
                conn.enroll_id, conn.enroll_frames, conn.enroll_replace = pid, [], replace
                return {"type": "enroll_started", "person_id": pid, "frames": ENROLL_FRAMES}
            if cmd == "enroll_cancel":
                conn.enroll_id, conn.enroll_frames, conn.enroll_replace = None, [], False
                return {"type": "enroll_cancelled"}
            if cmd == "monitor":
                if not msg.get("on", True):
                    conn.monitor = False
                    return {"type": "monitor_stopped"}
                live = self.sessions.get(conn.session_id) if conn.session_id else None
                if live is not None and not live.cancelled and not live.session.state.is_final:
                    return {
                        "type": "error",
                        "message": "під час сеансу верифікації моніторинг недоступний",
                    }
                conn.session_id = conn.enroll_id = None
                conn.enroll_frames = []
                conn.monitor = True
                self.reload_gallery()
                return {"type": "monitor_started", "monitor": self.monitor_status()}
        return {"type": "error", "message": f"невідома команда {cmd!r}"}

    def disconnect(self, conn: StreamConnection) -> None:
        """Браузер закрито посеред сеансу: сеанс переривається, відео шифрується."""
        with self.lock:
            live = self.sessions.get(conn.session_id) if conn.session_id else None
            if live is not None:
                self._cancel(live)

    def process_frame(self, conn: StreamConnection, t: float, payload: bytes) -> dict:
        """Обробляє кадр з WebSocket у режимі з'єднання і повертає відповідь."""
        frame = (
            cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR) if payload else None
        )
        if frame is None:
            return {"type": "frame_error", "message": "кадр не розпізнано (очікується JPEG)"}
        self.last_frame_at = time.time()
        if not self.trust_client_time or not np.isfinite(t):
            t = self.clock()
        if conn.monitor:
            with self.lock:
                return jsonable(self._monitor_frame(conn, t, frame))
        with self.lock:
            live = self.sessions.get(conn.session_id) if conn.session_id else None
            active = live is not None and not live.cancelled and not live.session.state.is_final
            # еталон заявленої особи: якщо в кадрі кілька людей, сеанс стежить саме за нею
            target = live.session.enrolled if active else None
            data, timings = self.pipeline.process(
                frame, t, landmarks=True, hands=active and needs_hands(live.session), target=target
            )
            session_ms = None
            if active:
                if live.recorder is not None:
                    live.recorder.write(frame, t)
                    # роздільність відео – за першим кадром (наступні кадри SessionRecorder
                    # масштабує до неї)
                    cond = live.metadata["conditions"]
                    if cond.get("resolution") is None:
                        cond["resolution"] = f"{frame.shape[1]}x{frame.shape[0]}"
                elif live.mode == "verify":
                    self._keep_frame(live, frame, t, data)
                tp = time.perf_counter()
                live.manager.on_frame(live.session.id, data)
                session_ms = (time.perf_counter() - tp) * 1000
                if live.session.state.is_final:
                    live.final_frame_ms = session_ms
                    self._finish(live)
            self.stats.add(timings, session_ms)
            msg = {
                "type": "frame",
                "t": t,
                "size": list(data.size),
                "face": None if data.face is None else np.round(data.face).astype(int).ravel(),
                "hand": None if data.hand is None else np.round(data.hand).astype(int).ravel(),
                "hands": [np.round(h).astype(int).ravel() for h in (data.hands or [])],
                "box": None,
                "timings": {k: round(v, 1) for k, v in timings.items()},
                "fps": round(self.stats.fps(), 1),
                "pad_ms": None
                if session_ms is None
                else round(timings["landmarks_ms"] + session_ms, 1),
                "check": self._check(data),
            }
            box = self.pipeline.last_box
            if box is not None:
                msg["box"] = [*(float(v) for v in box.bbox), float(box.score)]
            msg["faces"] = self._label_faces(box)
            if conn.enroll_id is not None:
                msg["enroll"] = self._enroll_step(conn, data)
            if live is not None:
                msg["session"] = self.snapshot(live)
        return jsonable(msg)

    def _label_faces(self, target) -> list[dict]:
        """Усі впевнені обличчя кадру з найближчим еталоном: хто в кадрі, крім заявленої особи."""
        found = self.pipeline.last_faces
        if not found:
            return []
        matches = self.gallery.search(np.stack([e for _, e in found]))
        return [
            {
                "box": [float(v) for v in box.bbox],
                "person_id": m.person_id,
                "known": m.known,
                "similarity": m.similarity if math.isfinite(m.similarity) else None,
                "target": box is target,
            }
            for (box, _), m in zip(found, matches)
        ]

    def _keep_frame(self, live: LiveSession, frame: np.ndarray, t: float, data) -> None:
        """Кадр сеансу верифікації для перегляду (зменшений JPEG у пам'яті) і знімок обличчя."""
        if (
            live.snapshot is None
            and data.embedding is not None
            and self.pipeline.last_box is not None
            and data.det_score >= self.manager.settings.min_det_score
        ):
            live.snapshot = face_snapshot(frame, self.pipeline.last_box.bbox)
        if len(live.frames) >= REVIEW_MAX_FRAMES:
            return
        if live.frames and t - live.frames[-1][0] < REVIEW_FRAME_GAP_S:
            return
        live.frames.append((t, encode_frame(frame)))
        live.marks.append(review_marks(data, self.pipeline.last_box, frame.shape[1]))

    def _check(self, data) -> dict:
        """Блок «Перевірка виконання»: кількість точок і кути голови."""
        yaw = pitch = None
        if data.face is not None:
            try:
                yaw, pitch, _ = self.pipeline.verifier.head_pose(data.face, data.size)
            except Exception:  # кути лише для відображення
                pass
        return {
            "face_points": 0 if data.face is None else len(data.face),
            "hand_points": 0 if data.hand is None else len(data.hand),
            "hands": len(data.hands) if data.hands else (0 if data.hand is None else 1),
            "yaw": yaw,
            "pitch": pitch,
            "det_score": data.det_score,
            "embedding": data.embedding is not None,
        }

    def _enroll_step(self, conn: StreamConnection, data) -> dict:
        pid = conn.enroll_id
        if len(self.pipeline.last_faces) > 1:
            # еталон має належати одній людині: кадри з кількома обличчями не враховуються
            return {
                "person_id": pid,
                "progress": len(conn.enroll_frames) / ENROLL_FRAMES,
                "done": False,
                "warning": "У кадрі кілька облич: під час реєстрації має бути лише одна особа",
            }
        conn.enroll_frames.append(data)
        n = len(conn.enroll_frames)
        if n < ENROLL_FRAMES:
            return {"person_id": pid, "progress": n / ENROLL_FRAMES, "done": False}
        emb = enroll_embedding(conn.enroll_frames, self.manager.settings.min_det_score)
        replace = conn.enroll_replace
        conn.enroll_id, conn.enroll_frames, conn.enroll_replace = None, [], False
        if not replace and self.person_exists(pid):
            # еталон з тим самим псевдонімом додано, поки збиралися кадри (наприклад, з фото)
            return {
                "person_id": pid,
                "progress": 1.0,
                "done": True,
                "ok": False,
                "code": "person_exists",
                "message": f"особу {pid} тим часом додано до бази; еталон не змінено",
            }
        if emb is None:
            return {
                "person_id": pid,
                "progress": 1.0,
                "done": True,
                "ok": False,
                "message": "обличчя не виявлено з потрібною упевненістю, повторіть реєстрацію",
            }
        existed = self.person_exists(pid)
        stored = self.store_embedding(pid, emb)
        log.info(
            "еталон %s зареєстровано (%s)%s",
            pid,
            stored,
            ", попередній замінено" if existed else "",
        )
        result = {"person_id": pid, "progress": 1.0, "done": True, "ok": True, "stored": stored}
        if existed:
            result["replaced"] = True
        return result

    # ----- моніторинг: ідентифікація 1:N -----

    def reload_gallery(self) -> None:
        """Перечитує еталони всіх осіб: з пам'яті сервера і з data/enrolled (з ключем)."""
        items, locked = {}, []
        for p in self.participants():
            emb, _ = self.load_enrolled(p["id"])
            if emb is None:
                locked.append(p["id"])
            else:
                items[p["id"]] = emb
        self.gallery.replace(items)
        self.gallery_locked = locked
        log.info(
            "моніторинг: еталонів %d, не розшифровано %d (%s)",
            len(self.gallery),
            len(locked),
            self.gallery.backend,
        )

    def monitor_status(self) -> dict:
        """База еталонів, поріг і журнал подій для вкладки «Моніторинг»."""
        return jsonable(
            {
                "threshold": self.gallery.threshold,
                "backend": self.gallery.backend,
                "ids": self.gallery.ids,
                "locked": self.gallery_locked,
                "key_set": self.key is not None,
                "settings": self.monitor.to_dict(),
                "events": self.incidents(),
            }
        )

    def _event(
        self,
        kind: str,
        person_id: str | None,
        similarity: float | None,
        snapshot: bytes | None = None,
        **extra,
    ) -> dict:
        """Запис журналу інцидентів.

        level: alarm – невідома особа або атака, warn – перевірку не пройдено,
        ok – справжнє подання, info – відома особа в кадрі. Знімок обличчя
        зберігається лише в пам'яті сервера (останні MAX_SNAPSHOTS).
        """
        now = datetime.now()
        ev_id = next(self._event_ids)
        if kind == "pad":
            # перевірку, перервану оператором або розривом зв'язку, лише записано в журнал
            # (без сповіщення)
            level = {
                "attack": "alarm",
                "failed": "warn",
                "bona_fide": "ok",
                "cancelled": "info",
            }.get(extra.get("decision"), "warn")
        else:
            level = "alarm" if kind == "unknown" else "info"
        if snapshot is not None:
            self.snapshots[ev_id] = snapshot
            while len(self.snapshots) > MAX_SNAPSHOTS:
                self.snapshots.popitem(last=False)
        ev = {
            "id": ev_id,
            "time": now.strftime("%H:%M:%S"),
            "date": now.strftime("%Y-%m-%d"),
            "kind": kind,
            "level": level,
            "person_id": person_id,
            "similarity": similarity,
            **extra,
        }
        self._retain_event(ev)
        self._append_event(ev)
        return ev

    def _retain_event(self, event: dict) -> None:
        self.events.append(event)
        # Підсумок дня враховує також події, які вже вийшли з обмеженого журналу в пам'яті.
        day = self.day_counts.setdefault(event["date"], {})
        kind = event["kind"]
        name = f"pad_{event.get('decision')}" if kind == "pad" else kind
        day[name] = day.get(name, 0) + 1

    def _restore_events(self) -> int:
        last_id = 0
        try:
            with self.incident_log.open("rb") as journal:
                for line in journal:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if (
                        not isinstance(event, dict)
                        or type(event.get("id")) is not int
                        or event["id"] <= last_id
                        or not all(
                            isinstance(event.get(key), str)
                            for key in ("date", "time", "kind", "level")
                        )
                    ):
                        continue
                    self._retain_event(event)
                    last_id = event["id"]
        except FileNotFoundError:
            pass
        except OSError:
            log.exception("не вдалося прочитати журнал інцидентів")
        return last_id

    def _append_event(self, event: dict) -> None:
        # Посилання на кадри перегляду дійсне лише в межах поточного процесу.
        metadata = {key: value for key, value in event.items() if key != "review"}
        line = (json.dumps(jsonable(metadata), ensure_ascii=False) + "\n").encode("utf-8")
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            with open(
                self.incident_log, "a+b", opener=lambda path, flags: os.open(path, flags, 0o600)
            ) as journal:
                if journal.seek(0, os.SEEK_END):
                    journal.seek(-1, os.SEEK_END)
                    if journal.read(1) != b"\n":
                        line = b"\n" + line
                journal.write(line)
        except OSError:
            log.exception("не вдалося записати інцидент %s", event["id"])

    def incidents(self, limit: int | None = None) -> list[dict]:
        """Журнал інцидентів, найновіші першими; snapshot – чи є знімок у пам'яті,
        review – сеанс, який ще можна переглянути (кадри в пам'яті сервера)."""
        events = list(self.events)
        if limit is not None:
            events = events[-limit:]
        return jsonable(
            [
                {
                    **ev,
                    "snapshot": ev["id"] in self.snapshots,
                    "review": ev.get("review")
                    if ev.get("review") in self.memory_reviews
                    else None,
                }
                for ev in events[::-1]
            ]
        )

    def incident_snapshot(self, ev_id: int) -> bytes:
        """Знімок обличчя події з пам'яті; немає – HTTP 404."""
        jpeg = self.snapshots.get(ev_id)
        if jpeg is None:
            raise HTTPException(
                404, "знімка немає: зберігаються лише останні знімки і лише до перезапуску сервера"
            )
        return jpeg

    def _held_identity(self, bbox) -> str | None:
        """Особа, яку щойно впізнали в рамці, що перекривається з bbox, або None."""
        best, best_iou = None, KNOWN_HOLD_IOU
        for pid, (_, kb) in self.known_boxes.items():
            if pid not in self.gallery:  # еталон видалено: особа більше не «своя»
                continue
            iou = box_iou(bbox, kb)
            if iou >= best_iou:
                best, best_iou = pid, iou
        return best

    def _unknown_keys(self, unknown: list, t: float) -> list[str]:
        """Ключі присутності для невідомих облич кадру (список пар рамка–ембединг).

        Обличчя вважається тим самим, що й у попередніх кадрах, якщо його рамка перекривається
        з попередньою (IoU не менше UNKNOWN_TRACK_IOU) або ембединги подібні не менше за поріг
        розпізнавання. Інакше це нове невідоме обличчя з власним ключем «?N», тож двоє невідомих
        у кадрі дають дві події, а не одну.
        """
        tracks = [
            (k, e)
            for k, e in self.presence.items()
            if k.startswith("?") and t - e["last"] <= self.monitor.event_gap_s
        ]
        pairs = []
        for i, (bbox, emb) in enumerate(unknown):
            for k, e in tracks:
                iou = box_iou(bbox, e["box"])
                sim = cosine(emb, e["emb"])
                score = (sim if sim >= self.gallery.threshold else 0.0) + (
                    iou if iou >= UNKNOWN_TRACK_IOU else 0.0
                )
                if score > 0:
                    pairs.append((score, i, k))
        keys: list[str | None] = [None] * len(unknown)
        used = set()
        for _, i, k in sorted(pairs, reverse=True):
            if keys[i] is None and k not in used:
                keys[i] = k
                used.add(k)
        return [k if k is not None else f"?{next(self._unknown_ids)}" for k in keys]

    def _monitor_frame(self, conn: StreamConnection, t: float, frame: np.ndarray) -> dict:
        """Кадр моніторингу: усі обличчя, найближчий еталон кожного, журнал і сповіщення.

        Подія «особа з'явилася» потрапляє в журнал, коли особу (або невідоме обличчя)
        розпізнано confirm_frames кадрів поспіль: окремий кадр з розмитим обличчям
        не дає хибного сповіщення. Поки особа лишається в кадрі (з пропусками не
        довшими за event_gap_s), повторна подія не пишеться. Стан присутності спільний
        для всіх з'єднань, тому перепідключення браузера не дає повторних подій.
        """
        st = self.monitor
        found, timings = self.pipeline.faces(frame, st.min_det_score, st.max_faces)
        tm = time.perf_counter()
        matches = self.gallery.search(np.stack([e for _, e in found])) if found else []
        timings["search_ms"] = (time.perf_counter() - tm) * 1000
        timings["total_ms"] += timings["search_ms"]
        self.stats.add(timings, None)

        faces, seen, unknown = [], {}, []
        for pid in [p for p, (tk, _) in self.known_boxes.items() if t - tk > KNOWN_HOLD_S]:
            del self.known_boxes[pid]
        for (box, emb), m in zip(found, matches):
            face = {
                "box": [float(v) for v in box.bbox],
                "det_score": float(box.score),
                "person_id": m.person_id,
                "similarity": m.similarity,
                "known": m.known,
                "nearest": m.nearest,
            }
            faces.append(face)
            sim = m.similarity if math.isfinite(m.similarity) else None
            if m.known:
                self.known_boxes[m.person_id] = (t, np.asarray(box.bbox, dtype=float))
            else:
                held = self._held_identity(box.bbox)
                if held is not None:
                    # та сама людина на тому самому місці щойно була впізнана:
                    # поворот голови чи розмиття
                    face.update(
                        person_id=held, known=True, held=True, similarity=None, nearest=None
                    )
                    sim = None
            if face["known"]:
                pid = face["person_id"]
                prev = seen.get(pid)
                if prev is None or (sim is not None and (prev[0] is None or sim > prev[0])):
                    seen[pid] = (sim, box.bbox, face)
            else:
                unknown.append((box, emb, sim, face))
        keys = self._unknown_keys([(box.bbox, emb) for box, emb, _, _ in unknown], t)
        for key, (box, emb, sim, face) in zip(keys, unknown):
            seen[key] = (sim, box.bbox, face)
            self.presence.setdefault(key, {"streak": 0, "last": t, "logged": False}).update(
                emb=np.asarray(emb, dtype=np.float32), box=np.asarray(box.bbox, dtype=float)
            )

        for key, entry in list(self.presence.items()):
            if key not in seen:
                entry["streak"] = 0
                if t - entry["last"] > st.event_gap_s:
                    del self.presence[key]
        for key, (sim, bbox, face) in seen.items():
            entry = self.presence.get(key)
            if entry is None or t - entry["last"] > st.event_gap_s:
                entry = self.presence[key] = {
                    **(entry or {}),
                    "streak": 0,
                    "last": t,
                    "logged": False,
                }
            entry["streak"] += 1
            entry["last"] = t
            if entry["streak"] >= st.confirm_frames and not entry["logged"]:
                entry["logged"] = True
                known = face["known"]
                self._event(
                    "known" if known else "unknown",
                    face["person_id"],
                    sim,
                    snapshot=face_snapshot(frame, bbox),
                    nearest=None if known else face["nearest"],
                )
                if not known:
                    log.warning("моніторинг: невідома особа, подібність %s", sim)

        if unknown:
            sims = [sim for _, _, sim, _ in unknown if sim is not None]
            self.unknown_seen = {"count": len(unknown), "similarity": max(sims) if sims else None}
        held = any(
            k.startswith("?") and e["logged"] and t - e["last"] <= ALERT_HOLD_S
            for k, e in self.presence.items()
        )
        alert = dict(self.unknown_seen) if held else None
        h, w = frame.shape[:2]
        return {
            "type": "frame",
            "t": t,
            "size": [w, h],
            "face": None,
            "hand": None,
            "hands": [],
            "box": None,
            "timings": {k: round(v, 1) for k, v in timings.items()},
            "fps": round(self.stats.fps(), 1),
            "pad_ms": None,
            "check": {
                "face_points": 0,
                "hand_points": 0,
                "hands": 0,
                "yaw": None,
                "pitch": None,
                "det_score": faces[0]["det_score"] if faces else 0.0,
                "embedding": bool(faces),
            },
            "monitor": {
                "faces": faces,
                "alert": alert,
                "threshold": self.gallery.threshold,
                "gallery": len(self.gallery),
                "events": self.incidents(EVENTS_IN_FRAME),
            },
        }

    # ----- записи набору даних -----

    def _recording_dirs(self) -> list[Path]:
        if not self.recordings_dir.exists():
            return []
        dirs = [d for d in self.recordings_dir.iterdir() if d.is_dir()]
        return sorted(
            dirs, key=lambda d: (_stamp_of(d.name) or f"{d.stat().st_mtime:020.3f}", d.name)
        )

    def _sessions(self) -> list[SessionRef]:
        """Сеанси записів: живі записи і сеанси імпортованих записів (підтеки <запис>_sNN)."""
        return find_sessions(self._recording_dirs())

    def _find_session(self, uid: str) -> SessionRef:
        if not UID_RE.match(uid or ""):
            raise HTTPException(404, f"запис {uid} не знайдено")
        ref = next((r for r in self._sessions() if r.uid == uid), None)
        if ref is None:
            raise HTTPException(404, f"запис {uid} не знайдено")
        return ref

    def recordings(self) -> dict:
        """Список записів набору даних і підсумок за учасниками."""
        if self.key is None:
            raise HTTPException(
                409, "записи зашифровано: задайте PAD_DATASET_KEY і перезапустіть сервер"
            )
        rows = []
        # S-NNNN – порядковий номер сеансу за часом запису (теки впорядковано за міткою часу
        # в імені), тому новий запис номерів наявних не змінює
        for i, ref in enumerate(self._sessions(), start=1):
            row = {
                "name": ref.uid,
                "id": session_number(i),
                "participant": ref.uid.split("_")[0],
                "layout": ref.layout,
                "recording": ref.recording.name,
                "reviewable": False,
            }
            enc = ref.annotation
            if not enc.exists():
                row["status"] = "incomplete"  # сеанс перервано: є лише video.mp4.enc
                rows.append(row)
                continue
            try:
                rec = read_json_encrypted(enc, self.key)
            except DecryptionError:
                row["status"] = "locked"
                rows.append(row)
                continue
            meta, dec = rec.get("metadata", {}), rec.get("decision", {})
            expl = dec.get("explanation", {})
            attempts = expl.get("attempts") or [[]]
            cond = meta.get("conditions", {})
            reviewed = bool(rec.get("annotation", {}).get("reviewed"))
            series_t = (expl.get("series") or {}).get("t") or []
            duration = expl.get("duration_s")
            if duration is None and len(series_t) > 1:
                duration = series_t[-1] - series_t[0]
            row.update(
                {
                    "participant": meta.get("participant", row["participant"]),
                    "presentation_type": meta.get("presentation_type"),
                    "swap_tool": meta.get("swap_tool", ""),
                    "target_face": meta.get("target_face", ""),
                    "claimed_identity": meta.get("claimed_identity"),
                    "challenges": [challenge_code(c) for c in attempts[-1]],
                    "attempts": len(expl.get("attempts") or []),
                    "lighting": cond.get("lighting"),
                    "resolution": cond.get("resolution"),
                    "webcam": cond.get("webcam"),
                    "duration_s": duration,
                    "decision": dec.get("decision"),
                    "score": dec.get("score"),
                    "status": "failed"
                    if dec.get("decision") == "failed"
                    else ("reviewed" if reviewed else "pending"),
                    "note": rec.get("annotation", {}).get("note", ""),
                    "interface": meta.get(
                        "interface", "remote" if ref.layout == "imported" else "cli"
                    ),
                    "session_index": meta.get("session_index"),
                    "performed": sum(bool(c.get("performed")) for c in attempts[-1]),
                    "reviewable": True,
                }
            )
            rows.append(row)
        complete = [r for r in rows if r.get("presentation_type")]
        summary = {
            "participants": len({r["participant"] for r in complete}),
            "sessions": len(complete),
            "bona_fide": sum(r["presentation_type"] == "bona_fide" for r in complete),
            "attack": sum(r["presentation_type"] == "attack" for r in complete),
            "tools": len(
                {
                    r["swap_tool"]
                    for r in complete
                    if r["presentation_type"] == "attack" and r["swap_tool"]
                }
            ),
            "targets": len({r["target_face"] for r in complete if r["target_face"]}),
            "reviewed": sum(r["status"] == "reviewed" for r in complete),
        }
        return jsonable({"rows": rows[::-1], "summary": summary})

    def review(self, name: str, req: ReviewRequest) -> dict:
        """Зберігає позначку перевірки і примітку в анотації запису."""
        if self.key is None:
            raise HTTPException(409, "записи зашифровано: задайте PAD_DATASET_KEY")
        ref = self._find_session(name)
        enc = ref.annotation
        if not enc.exists():
            raise HTTPException(409, "сеанс не завершено, анотації немає")
        with self.lock:
            rec = read_json_encrypted(enc, self.key)
            rec["annotation"] = {
                "reviewed": req.reviewed,
                "note": req.note.strip(),
                "reviewed_at": datetime.now().isoformat(timespec="seconds"),
            }
            data = json.dumps(rec, ensure_ascii=False, indent=1, default=_json_default).encode(
                "utf-8"
            )
            write_encrypted(ref.folder / "session.json", data, self.key)
        return {"name": name, "status": "reviewed" if req.reviewed else "pending"}

    # ----- перегляд сеансу -----

    def _memory_review(self, uid: str) -> tuple[dict, list[bytes]] | None:
        """Завершений сеанс верифікації, кадри якого ще в пам'яті сервера."""
        with self.lock:
            live = self.memory_reviews.get(uid)
            if live is None or not live.frames or live.decision is None:
                return None
            t0 = live.session.t_started or 0.0
            frames = list(live.frames)
            marks = list(live.marks)
            record = {
                "metadata": {
                    "claimed_identity": live.session.claimed_person_id,
                    "interface": "web",
                    "source": "monitor" if live.origin == "monitor" else "verify",
                },
                "settings": live.manager.settings.to_dict(),
                "decision": live.decision,
            }
        meta = build_meta(
            record, [t - t0 for t, _ in frames], uid=uid, layout="memory", frame_size=None
        )
        h, w = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_GRAYSCALE).shape[:2]
        meta["frames"].update(
            width=w, height=h, marks=marks if len(marks) == len(frames) else None
        )
        meta["code"] = live.code
        return meta, [jpeg for _, jpeg in frames]

    def _prepared(self, uid: str) -> ReviewData:
        """Запис з data/recordings, підготовлений до перегляду (кеш LRU у пам'яті)."""
        if self.key is None:
            raise HTTPException(
                409,
                "записи зашифровано: щоб переглянути сеанс, задайте PAD_DATASET_KEY "
                "і перезапустіть сервер",
            )
        ref = self._find_session(uid)
        with self.review_lock:
            data = self.review_cache.get(uid)
            if data is not None:
                self.review_cache.move_to_end(uid)
                return data
            try:
                data = prepare(
                    ref, self.key, self.manager.classifier, self.manager.settings.threshold
                )
            except DecryptionError as exc:
                raise HTTPException(
                    409, f"запис не розшифровано: інший ключ або файл пошкоджено ({exc})"
                ) from exc
            except ReviewError as exc:
                raise HTTPException(exc.status, str(exc)) from exc
            self.review_cache[uid] = data
            while len(self.review_cache) > REVIEW_CACHE:
                self.review_cache.popitem(last=False)
            log.info("перегляд %s: %d кадрів у пам'яті", uid, len(data.frames))
            return data

    def is_memory_review(self, uid: str) -> bool:
        """Чи є uid сеансом верифікації з кадрами в пам'яті."""
        with self.lock:
            return uid in self.memory_reviews

    def review_session(self, uid: str) -> dict:
        """Дані сеансу для перегляду: з пам'яті або з запису."""
        mem = self._memory_review(uid)
        if mem is not None:
            return jsonable(mem[0])
        meta = self._prepared(uid).meta
        # той самий номер S-NNNN, що й у списку записів: зв'язок рядка списку з теками запису
        number = next(
            (session_number(i) for i, r in enumerate(self._sessions(), start=1) if r.uid == uid),
            None,
        )
        return jsonable({**meta, "id": number})

    def review_frame(self, uid: str, index: int) -> bytes:
        """Кадр index сеансу у JPEG; немає – HTTP 404."""
        with self.lock:
            live = self.memory_reviews.get(uid)
            if live is not None and live.frames:
                if not 0 <= index < len(live.frames):
                    raise HTTPException(404, "кадру з таким номером немає")
                return live.frames[index][1]
        frames = self._prepared(uid).frames
        if not 0 <= index < len(frames):
            raise HTTPException(404, "кадру з таким номером немає")
        return frames[index]


def review_marks(data, box, width: int) -> dict:
    """Точки Face Mesh (кожна четверта, як на живому відео), кисті і рамка обличчя
    у координатах зменшеного кадру перегляду – щоб у записі сеансу було видно те саме,
    що під час нього."""
    k = min(1.0, REVIEW_WIDTH / width)

    def pts(a):
        return np.round(np.asarray(a, dtype=float) * k).astype(int).ravel().tolist()

    return {
        "face": None if data.face is None else pts(data.face[::4]),
        "hands": [pts(h) for h in (data.hands or ([] if data.hand is None else [data.hand]))],
        "box": None if box is None else [round(float(v) * k, 1) for v in box.bbox],
    }


# ----- захист від запитів зі сторонніх сайтів -----

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
MAX_BODY = 10 * 1024 * 1024  # фото для реєстрації – до 10 МБ (ТЗ)
MIN_IMAGE_SIDE = 80  # фото для реєстрації – не менше 80×80 пікселів (ТЗ)
MAX_WS_MESSAGE = 8 * 1024 * 1024  # один кадр JPEG через WebSocket
IMAGE_TYPES = (
    "image/jpeg",
    "image/png",
    "image/bmp",
    "image/webp",
    "application/octet-stream",
    "",
)
SECURITY_HEADERS = {
    "X-Frame-Options": "DENY",  # інтерфейс не можна вбудувати в чужу сторінку
    "Content-Security-Policy": "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def same_origin(origin: str | None, host: str) -> bool:
    """Запит з тієї самої сторінки: Origin відсутній (не браузер) або збігається з Host.

    Браузер додає Origin до кожного POST, PUT, DELETE і WebSocket, тому сторінка
    іншого сайту, відкрита в браузері оператора, не може змінити базу осіб чи
    підключитися до відеопотоку через 127.0.0.1.
    """
    if origin is None:
        return True
    parts = urlsplit(origin)
    return parts.scheme in ("http", "https") and parts.netloc.lower() == host.lower()


def local_hosts(host: str, port: int, extra: list[str] | tuple = ()) -> set[str]:
    """Допустимі значення заголовка Host для сервера на host:port (захист від DNS rebinding).

    Для 0.0.0.0 (контейнер Docker) допускаються локальні імена і явно задані extra
    (PAD_ALLOWED_HOSTS, наприклад ім'я сервера в локальній мережі).
    """
    local = host in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "::")
    names = {"127.0.0.1", "localhost", "[::1]"} if local else {host}
    names.update(h.strip() for h in extra if h.strip())
    # ім'я з портом («nas.local:8443») лишається як є, без порту – доповнюється портом сервера
    return {n.lower() if re.search(r"[^:]:\d+$", n) else f"{n}:{port}".lower() for n in names}


# ----- автентифікація і ролі -----

TOKEN_COOKIE = "frs_token"
#: запити без токена: вхід, вихід і доступні способи входу
PUBLIC_API = {
    "/api/auth/login",
    "/api/auth/logout",
    "/api/auth/providers",
    "/api/auth/google/start",
    CALLBACK_PATH,
}


def request_token(headers, cookies) -> str | None:
    """JWT із заголовка Authorization: Bearer (клієнти API) або з cookie (браузер)."""
    authz = headers.get("authorization", "")
    if authz.lower().startswith("bearer "):
        return authz[7:].strip() or None
    return cookies.get(TOKEN_COOKIE)


COMMON_API = ("/api/auth/", "/api/config", "/api/sessions")
RESEARCH_API = ("/api/recordings", "/api/review/", "/api/stats")


def admin_only(method: str, path: str) -> bool:
    """Дії, недоступні оператору: зміна бази осіб і налаштувань, облікові записи, набір даних."""
    if path.startswith(("/api/users", "/api/audit", "/api/recordings")):
        return True
    if method == "DELETE" and path.startswith("/api/persons/"):
        return True
    if method == "PUT" and path == "/api/settings":
        return True
    return method == "POST" and path.startswith("/api/participants/")


def role_allows(role: str, method: str, path: str) -> bool:
    """Права ролей на рівні API (ТЗ, підпункт 4.1.2.2, перелік г), пункт 4.2.1).

    Адміністратор – усі дії. Оператор – моніторинг, верифікація, журнал, перегляд бази осіб
    і налаштувань без їх зміни. Дослідник – лише дослідницька підсистема: запис сеансів
    набору даних, їх перегляд і розмітка. Режим сеансу (верифікація чи запис) додатково
    перевіряє POST /api/sessions.
    """
    if role == "admin" or path.startswith(COMMON_API):
        return True
    if role == "researcher":
        return path.startswith(RESEARCH_API)
    return not admin_only(method, path)


# ----- застосунок FastAPI -----


def create_app(
    service: PadService,
    allowed_hosts: set[str] | None = None,
    auth: Auth | None = None,
    secure_cookies: bool = False,
) -> FastAPI:
    """Застосунок FastAPI з REST, WebSocket і односторінковим інтерфейсом з pad/web.

    allowed_hosts – допустимі значення заголовка Host (None – без перевірки, для тестів).
    auth – облікові записи і JWT (None – без входу, лише для модульних тестів API).
    secure_cookies – cookie з токеном лише через HTTPS (сервер запущено з TLS).
    """
    app = FastAPI(
        title="FRS PAD",
        description="Прототип модуля виявлення атак підміни обличчя",
        version="0.2.0",
    )
    app.state.service = service
    app.state.auth = auth
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    google = GoogleLogin.from_env() if auth is not None else None
    google_origin = google.redirect_uri.removesuffix(CALLBACK_PATH).lower() if google else None
    google_secure = secure_cookies or bool(google_origin and google_origin.startswith("https://"))
    # Префікс __Host- забороняє піддоменам встановити cookie для OAuth-переходу.
    flow_cookie = f"__Host-{FLOW_COOKIE}" if google_secure else FLOW_COOKIE
    flow_path = "/" if google_secure else CALLBACK_PATH

    def host_ok(host: str) -> bool:
        return allowed_hosts is None or host.lower() in allowed_hosts

    def denied(detail: str, status: int) -> JSONResponse:
        return JSONResponse({"detail": detail}, status, headers=SECURITY_HEADERS)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.headers.get("host", "")
        path = request.url.path
        if not host_ok(host):
            return denied("невідома адреса сервера", 400)
        if request.method not in SAFE_METHODS:
            if (
                not same_origin(request.headers.get("origin"), host)
                or request.headers.get("sec-fetch-site") == "cross-site"
            ):
                log.warning("відхилено запит %s %s з іншого сайту", request.method, path)
                return denied("запит з іншого сайту відхилено", 403)
            length = request.headers.get("content-length")
            if length is not None and (not length.isdigit() or int(length) > MAX_BODY):
                return denied("запит завеликий", 413)
        request.state.user = None
        if auth is not None and path.startswith("/api/") and path not in PUBLIC_API:
            try:
                user, _ = auth.decode(request_token(request.headers, request.cookies))
            except AuthError as exc:
                return denied(str(exc), exc.status)
            if not role_allows(user.role, request.method, path):
                log.warning(
                    "%s (%s): відмовлено в доступі до %s %s",
                    user.email,
                    user.role,
                    request.method,
                    path,
                )
                return denied(
                    f"недостатньо прав: дія недоступна для ролі «{ROLE_TEXT[user.role]}»", 403
                )
            request.state.user = user
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        if request.url.path.startswith("/static/"):
            # браузер перевіряє ETag щоразу і після оновлення прототипу не бере старі app.js
            # і style.css з кешу
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    def audit(
        request: Request, action: str, target: str = "", changes: dict | None = None
    ) -> None:
        if auth is not None:
            auth.audit(request.state.user, action, target, changes)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    # ----- вхід і облікові записи -----

    def google_origin_ok(request: Request) -> bool:
        return google_origin == f'{request.url.scheme}://{request.headers.get("host", "").lower()}'

    def google_redirect(location: str) -> RedirectResponse:
        return RedirectResponse(location, status_code=303, headers={"Cache-Control": "no-store"})

    def set_session_cookie(
        response: Response, token: str, secure: bool, max_age: int | None = None
    ) -> None:
        response.set_cookie(
            TOKEN_COOKIE,
            token,
            max_age=max_age,
            path="/",
            httponly=True,
            samesite="strict",
            secure=secure,
        )

    @app.get("/api/auth/providers")
    def auth_providers(request: Request):
        body = {"google": google_origin_ok(request)}
        if google_origin and not body["google"]:
            # Google повертає користувача лише на зареєстровану адресу (redirect URI):
            # сторінка, відкрита з іншої адреси (127.0.0.1), показує посилання на неї
            body["google_origin"] = google_origin
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    @app.get("/api/auth/google/start")
    def google_start(request: Request):
        if auth is None or google is None or not google_origin_ok(request):
            return google_redirect("/?auth_error=google_unavailable")
        location, cookie = google.start(auth.secret)
        response = google_redirect(location)
        response.set_cookie(
            flow_cookie,
            cookie,
            max_age=FLOW_TTL_S,
            path=flow_path,
            httponly=True,
            samesite="lax",
            secure=google_secure,
        )
        return response

    @app.get(CALLBACK_PATH)
    def google_callback(request: Request):
        if auth is None or google is None or not google_origin_ok(request):
            return google_redirect("/?auth_error=google_unavailable")
        cookie = request.cookies.get(flow_cookie)
        state = request.query_params.get("state")
        code = request.query_params.get("code")
        if request.query_params.get("error") == "access_denied":
            response = google_redirect("/?auth_error=google_cancelled")
            response.delete_cookie(
                flow_cookie, path=flow_path, httponly=True, samesite="lax", secure=google_secure
            )
            return response
        try:
            if not (cookie and state and code) or "error" in request.query_params:
                raise GoogleLoginDenied
            email, subject = google.complete(cookie, state, code, auth.secret)
            auth.ensure_unlocked(email)
            user = auth.store.bind_google(email, subject)
            token, _ = auth.issue(user)
            response = google_redirect("/")
            auth.audit(user, "увійшов через Google")
            set_session_cookie(response, token, google_secure)
        except AuthError as exc:
            log.warning("вхід через Google відхилено: %s", exc)
            response = google_redirect(
                f"/?auth_error={'google_locked' if exc.status == 429 else 'google_denied'}"
            )
        except GoogleLoginDenied:
            log.warning("вхід через Google відхилено: недійсна відповідь Google")
            response = google_redirect("/?auth_error=google_denied")
        except (httpx.HTTPError, OSError) as exc:
            log.warning("не вдалося завершити вхід через Google: %s", type(exc).__name__)
            response = google_redirect("/?auth_error=google_unavailable")
        response.delete_cookie(
            flow_cookie, path=flow_path, httponly=True, samesite="lax", secure=google_secure
        )
        return response

    @app.post("/api/auth/login")
    async def login(req: LoginRequest):
        if auth is None:
            raise HTTPException(404, "вхід вимкнено")
        try:
            # bcrypt (cost 12) триває ~0,2 с – не в циклі подій, щоб не зупиняти відеопотік
            token, user, exp = await run_in_threadpool(auth.login, req.email, req.password)
        except AuthError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        response = JSONResponse(
            {"user": user.public(), "expires_at": utc_expiry(exp), "token": token}
        )
        # без «запам'ятати» cookie живе до закриття браузера, токен – не довше 24 год
        # у будь-якому разі
        set_session_cookie(response, token, secure_cookies, auth.ttl_s if req.remember else None)
        return response

    @app.post("/api/auth/logout")
    def logout(request: Request):
        if auth is not None:
            auth.logout(request_token(request.headers, request.cookies))
        response = JSONResponse({"ok": True})
        response.delete_cookie(
            TOKEN_COOKIE, path="/", httponly=True, samesite="strict", secure=secure_cookies
        )
        return response

    @app.get("/api/auth/me")
    def me(request: Request):
        user: User | None = request.state.user
        return {"auth": auth is not None, "user": user.public() if user else None}

    @app.get("/api/users")
    def get_users():
        return [u.public() for u in auth.store.list()] if auth else []

    @app.post("/api/users")
    async def post_user(req: UserCreateRequest, request: Request):
        if auth is None:
            raise HTTPException(404, "облікові записи вимкнено")
        try:
            user = await run_in_threadpool(auth.store.create, req.email, req.password, req.role)
        except AuthError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        audit(request, "user.create", user.email, {"role": user.role})
        return user.public()

    @app.patch("/api/users/{email}")
    async def patch_user(email: str, req: UserUpdateRequest, request: Request):
        if auth is None:
            raise HTTPException(404, "облікові записи вимкнено")
        me: User = request.state.user
        own = email.strip().lower() == me.email
        if own and req.active is False:
            raise HTTPException(409, "власний обліковий запис заблокувати не можна")
        # адміністратор не може випадково позбавити себе прав: роль змінює інший адміністратор
        if own and req.role is not None and req.role != me.role:
            raise HTTPException(
                403, "свою роль змінити не можна: це може зробити інший адміністратор"
            )
        try:
            user, changes = await run_in_threadpool(
                auth.store.update, email, req.role, req.active, req.password
            )
        except AuthError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        if changes:
            audit(request, "user.update", user.email, changes)
        return user.public()

    @app.get("/api/audit")
    def get_audit():
        return auth.audit_tail() if auth else []

    # ----- модуль виявлення атак і база осіб -----

    @app.get("/api/config")
    def get_config():
        return service.config()

    @app.get("/api/participants")
    def get_participants():
        return service.participants()

    @app.post("/api/participants/{person_id}/image")
    async def post_participant_image(person_id: str, request: Request, replace: bool = False):
        body = await request.body()
        if len(body) > MAX_BODY:
            raise HTTPException(413, "фото більше 10 МБ")
        if request.headers.get("content-type", "").split(";")[0].strip() not in IMAGE_TYPES:
            raise HTTPException(415, "очікується зображення JPEG, PNG або BMP")
        result = await run_in_threadpool(service.enroll_image, person_id, body, replace)
        changes = {"source": "photo", "stored": result["stored"]}
        if result.get("replaced"):
            changes["replaced"] = True
        audit(request, "person.add", result["person_id"], changes)
        return result

    @app.post("/api/sessions")
    def post_session(req: SessionRequest, request: Request):
        user: User | None = request.state.user
        if req.mode == "record" and user is not None and user.role == "operator":
            raise HTTPException(403, "запис набору даних доступний адміністратору і досліднику")
        if req.mode == "verify" and user is not None and user.role == "researcher":
            raise HTTPException(403, "верифікація доступна адміністратору і оператору")
        if user is not None:
            req.operator_id = user.email  # оператора визначає вхід до системи, а не тіло запиту
        return service.create_session(req)

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: int):
        with service.lock:
            return service.snapshot(service.get(session_id))

    @app.post("/api/sessions/{session_id}/cancel")
    def cancel_session(session_id: int):
        return service.cancel(session_id)

    @app.get("/api/recordings")
    def get_recordings():
        return service.recordings()

    @app.post("/api/recordings/{name}/review")
    def review_recording(name: str, req: ReviewRequest, request: Request):
        result = service.review(name, req)
        audit(request, "recording.review", name, {"reviewed": req.reviewed})
        return result

    @app.get("/api/stats")
    def get_stats():
        with service.lock:
            stats = service.stats
            return jsonable(stats.summary()) if stats.frames or stats.decisions else {"frames": 0}

    @app.get("/api/monitor")
    def get_monitor():
        with service.lock:
            return service.monitor_status()

    @app.get("/api/persons")
    def get_persons():
        with service.lock:
            return service.persons()

    @app.delete("/api/persons/{person_id}")
    def delete_person(person_id: str, request: Request):
        result = service.delete_person(person_id)
        audit(
            request,
            "person.delete",
            result["person_id"],
            {"deleted_files": result["deleted_files"]},
        )
        return result

    @app.get("/api/dashboard")
    def get_dashboard():
        with service.lock:
            return service.dashboard()

    @app.get("/api/settings")
    def get_settings():
        with service.lock:
            return service.settings_view()

    @app.put("/api/settings")
    def put_settings(req: SettingsRequest, request: Request):
        check_thresholds(req)
        with service.lock:
            before = {
                "recognition_threshold": service.gallery.threshold,
                "pad_threshold": service.manager.settings.threshold,
            }
        result = service.update_settings(req)
        changes = {k: [v, result[k]] for k, v in before.items() if result[k] != v}
        if changes:
            audit(request, "settings.update", "thresholds", changes)
        return result

    @app.get("/api/incidents")
    def get_incidents():
        with service.lock:
            return service.incidents()

    @app.get("/api/incidents/{event_id}/snapshot.jpg")
    def get_incident_snapshot(event_id: int):
        with service.lock:
            jpeg = service.incident_snapshot(event_id)
        return Response(jpeg, media_type="image/jpeg", headers=NO_STORE)

    def review_allowed(request: Request, uid: str) -> None:
        """Сеанси верифікації з пам'яті бачать адміністратор і оператор, записи набору даних –
        адміністратор і дослідник."""
        user: User | None = request.state.user
        if user is None or user.role == "admin":
            return
        memory = service.is_memory_review(uid)
        if user.role == "operator" and not memory:
            raise HTTPException(
                403, "перегляд записів набору даних доступний адміністратору і досліднику"
            )
        if user.role == "researcher" and memory:
            raise HTTPException(
                403, "перегляд сеансів верифікації доступний адміністратору і оператору"
            )

    @app.get("/api/review/{uid}")
    def get_review(uid: str, request: Request):
        review_allowed(request, uid)
        return service.review_session(uid)

    @app.get("/api/review/{uid}/frame/{index}.jpg")
    def get_review_frame(uid: str, index: int, request: Request):
        review_allowed(request, uid)
        return Response(
            service.review_frame(uid, index), media_type="image/jpeg", headers=NO_STORE
        )

    @app.websocket("/ws/stream")
    async def stream(ws: WebSocket):
        host = ws.headers.get("host", "")
        if not host_ok(host) or not same_origin(ws.headers.get("origin"), host):
            log.warning("відхилено WebSocket з іншого сайту: %s", ws.headers.get("origin"))
            await ws.close(code=1008)
            return
        user: User | None = None
        token = request_token(ws.headers, ws.cookies)
        if auth is not None:
            try:
                user, _ = auth.decode(token)
            except AuthError:
                # з'єднання приймається і одразу закривається з кодом 4401: браузер бачить код
                # (відмова до accept дає лише 1006) і показує форму входу замість повторних спроб
                await ws.accept()
                await ws.close(code=4401)
                return
        await ws.accept()
        conn = StreamConnection()
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if auth is not None:
                    # вихід, блокування облікового запису і кінець строку токена діють
                    # і на відкритий потік
                    try:
                        user, _ = auth.decode(token)
                    except AuthError:
                        await ws.close(code=4401)
                        break
                if msg.get("bytes") is not None:
                    data = msg["bytes"]
                    if len(data) > MAX_WS_MESSAGE:
                        reply = {"type": "frame_error", "message": "кадр завеликий"}
                    elif len(data) <= 8:
                        reply = {"type": "frame_error", "message": "кадр без даних"}
                    else:
                        (t,) = struct.unpack_from("<d", data)
                        reply = await run_in_threadpool(service.process_frame, conn, t, data[8:])
                        enrolled = reply.get("enroll") if isinstance(reply, dict) else None
                        if auth is not None and enrolled and enrolled.get("ok"):
                            changes = {"source": "camera", "stored": enrolled.get("stored")}
                            if enrolled.get("replaced"):
                                changes["replaced"] = True
                            auth.audit(user, "person.add", enrolled["person_id"], changes)
                elif msg.get("text") is not None:
                    try:
                        cmd = json.loads(msg["text"]) if len(msg["text"]) <= MAX_WS_MESSAGE else {}
                    except json.JSONDecodeError:
                        cmd = {}
                    cmd = cmd if isinstance(cmd, dict) else {}
                    if user is not None and user.role != "admin" and cmd.get("cmd") == "enroll":
                        reply = {
                            "type": "error",
                            "message": "реєстрація еталона доступна лише адміністратору",
                        }
                    elif (
                        user is not None
                        and user.role == "researcher"
                        and cmd.get("cmd") == "monitor"
                    ):
                        reply = {
                            "type": "error",
                            "message": "моніторинг недоступний для ролі «дослідник»",
                        }
                    else:
                        reply = await run_in_threadpool(service.command, conn, cmd)
                else:
                    continue
                await ws.send_text(json.dumps(reply, ensure_ascii=False, allow_nan=False))
        except WebSocketDisconnect:
            pass
        finally:
            await run_in_threadpool(service.disconnect, conn)

    return app
