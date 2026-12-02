"""Вимірювання показників технічного завдання, яких бракувало в пояснювальній записці.

Підкоманди (кожна записує JSON у теку --out, за замовчуванням runs/tz_measure_<дата>/):
    env       – конфігурація ПК: процесор, ОЗП, ОС, живлення, версії Python і бібліотек;
    sessions  – (A) тривалість сеансу верифікації і частка невиконаних викликів за 68 записаними
                сеансами пілотного набору (data/recordings, анотації та session.json);
    latency   – (B) затримка рішення після останнього виклику: записані сеанси відтворюються
                через FramePipeline і SessionManager з імітацією реального часу (кадр, що
                надійшов, поки сервер зайнятий попереднім, пропускається);
    fps       – (C) частота обробки кадрів 1280×720 під час верифікації з увімкненим модулем
                виявлення атак і витрати модуля на кадр (лише записи учасника P03, автора);
    api       – (D) час відповіді REST API: тимчасовий сервер на 127.0.0.1:8006 з копією
                data/demo у тимчасовій теці, 1 і 10 одночасних клієнтів;
    summary   – summary.md з таблицею «показник | вимога ТЗ | виміряно | виконано | умови»;
    all       – усе разом у цьому порядку.

Записи набору зашифровано (AES-256-GCM, pad/storage.py). Ключ береться зі змінної
PAD_DATASET_KEY, а якщо її не задано, з файлу ../ключ_PAD_DATASET_KEY.txt поруч із проєктом.
Ключ лишається лише в пам'яті: він не друкується, не журналюється і не записується. Відео
розшифровуються й декодуються в пам'яті, кадри та обличчя на диск не зберігаються.

--pad-root – тека з пакетом pad/ і configs/ (за замовчуванням корінь проєкту), щоб можна було
виміряти зафіксовану копію коду; моделі завжди беруться з <проєкт>/models.
Випадкові величини зафіксовано (SEED); виклики під час відтворення беруться з анотацій записів.

    python scripts/measure_tz.py all
    python scripts/measure_tz.py latency --limit 12
    python scripts/measure_tz.py api --tmp D:/temp
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import platform
import random
import secrets
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
KEY_FILE = ROOT.parent / "ключ_PAD_DATASET_KEY.txt"
SEED = 20261201
API_PORT = 8006
P03 = "P03"  # автор роботи: лише його кадри використовуються для вимірювання FPS

np = None  # numpy і cv2 імпортуються після налаштування sys.path (див. main)
cv2 = None


# ----- спільне -----


def setup_path(pad_root: Path) -> None:
    """Пакет pad – з pad_root (зафіксована копія коду або корінь проєкту)."""
    global np, cv2
    sys.path.insert(0, str(pad_root))
    import numpy as _np
    import cv2 as _cv2

    np, cv2 = _np, _cv2
    random.seed(SEED)
    np.random.seed(SEED)


def dataset_key() -> bytes | None:
    """Ключ набору даних лише в пам'яті: PAD_DATASET_KEY або файл ключа; None, якщо ключа немає."""
    value = os.environ.get("PAD_DATASET_KEY", "").strip()
    if not value and KEY_FILE.exists():
        value = KEY_FILE.read_text(encoding="utf-8-sig").strip()
    if not value:
        return None
    key = base64.b64decode(value, validate=True)
    if len(key) != 32:
        raise SystemExit("ключ набору даних має неправильну довжину")
    return key


def stat(values) -> dict | None:
    """Описова статистика: n, середнє, СКВ, медіана, p95, мінімум, максимум."""
    v = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not v:
        return None
    s = sorted(v)
    return {
        "n": len(v),
        "mean": statistics.fmean(v),
        "sd": statistics.stdev(v) if len(v) > 1 else 0.0,
        "median": statistics.median(v),
        "p95": float(np.percentile(s, 95)),
        "min": s[0],
        "max": s[-1],
    }


def write_json(out: Path, name: str, data: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )
    print(f"записано {path}")
    return path


def load_cfg(config: Path) -> dict:
    """Конфігурація з абсолютними шляхами до моделей проєкту."""
    from pad.runtime import load_config

    cfg = load_config(config)
    models = cfg.setdefault("models", {})
    for k in ("detector", "embedder"):
        if models.get(k) and not Path(models[k]).is_absolute():
            models[k] = str(ROOT / models[k])
    if cfg.get("classifier") and not Path(cfg["classifier"]).is_absolute():
        cfg["classifier"] = str(ROOT / cfg["classifier"])
    return cfg


def build(cfg: dict):
    """Конвеєр і SessionManager так само, як у scripts/serve.py (2 кисті, 3 обличчя), з прогрівом."""
    from pad.runtime import build_runtime

    pipeline, manager = build_runtime(cfg, None, max_hands=2, max_faces=3)
    pipeline.warmup()
    return pipeline, manager


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor()


def ram_bytes() -> int | None:
    if sys.platform == "win32":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return int(m.ullTotalPhys)
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def power_state() -> str | None:
    """Живлення від мережі чи від батареї (Windows)."""
    if sys.platform != "win32":
        return None
    import ctypes

    class SYSTEM_POWER_STATUS(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_byte),
            ("BatteryFlag", ctypes.c_byte),
            ("BatteryLifePercent", ctypes.c_byte),
            ("SystemStatusFlag", ctypes.c_byte),
            ("BatteryLifeTime", ctypes.c_ulong),
            ("BatteryFullLifeTime", ctypes.c_ulong),
        ]

    s = SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return None
    return {0: "батарея", 1: "мережа"}.get(s.ACLineStatus, "невідомо")


def cpu_load() -> int | None:
    """Поточне завантаження процесора, % (Windows, Win32_Processor.LoadPercentage); None, якщо невідомо."""
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        return int(float(out.replace(",", "."))) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class CpuMeter:
    """Завантаження процесора за інтервали start()–stop(): усі процеси і лише цей процес, %.

    Windows: GetSystemTimes (час простою, ядра і користувача всіх процесорів); час цього процесу –
    time.process_time(). Різниця показує, скільки забирали інші програми під час вимірювання.
    """

    def __init__(self):
        self.busy = self.total = self.own = self.wall = 0.0
        self._s = None

    @staticmethod
    def _system():
        if sys.platform != "win32":
            return None
        import ctypes
        from ctypes import wintypes

        idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)
        ):
            return None

        def val(f):
            return (f.dwHighDateTime << 32 | f.dwLowDateTime) / 1e7

        return val(idle), val(kern) + val(user)  # час ядра включає простій

    def start(self) -> "CpuMeter":
        self._s = (self._system(), time.process_time(), time.perf_counter())
        return self

    def stop(self) -> "CpuMeter":
        sys0, p0, w0 = self._s
        sys1 = self._system()
        if sys0 and sys1:
            total = sys1[1] - sys0[1]
            self.total += total
            self.busy += total - (sys1[0] - sys0[0])
        self.own += time.process_time() - p0
        self.wall += time.perf_counter() - w0
        return self

    def result(self) -> dict:
        ncpu = os.cpu_count() or 1
        total = self.total or self.wall * ncpu
        return {
            "cpu_busy_all_processes_percent": round(100 * self.busy / total, 1)
            if self.total
            else None,
            "cpu_this_process_percent": round(100 * self.own / total, 1) if total else None,
            "wall_s": round(self.wall, 1),
        }


def env_info() -> dict:
    import onnxruntime
    import mediapipe
    import fastapi
    import httpx
    import uvicorn

    ram = ram_bytes()
    return {
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "ram_gib": round(ram / 2**30, 1) if ram else None,
        "os": platform.platform(),
        "power": power_state(),
        "python": platform.python_version(),
        "onnxruntime": onnxruntime.__version__,
        "onnxruntime_providers": onnxruntime.get_available_providers(),
        "opencv": cv2.__version__,
        "mediapipe": mediapipe.__version__,
        "numpy": np.__version__,
        "fastapi": fastapi.__version__,
        "httpx": httpx.__version__,
        "uvicorn": uvicorn.__version__,
        "gpu_used": False,
        "cpu_load_percent_before": cpu_load(),
    }


# ----- записи набору даних -----


def recordings(root: Path) -> list[Path]:
    """Теки імпортованих записів (annotation.json.enc + теки сеансів)."""
    return sorted(p for p in root.iterdir() if (p / "annotation.json.enc").exists())


def session_records(rec: Path, key: bytes) -> list[tuple[Path, dict]]:
    from pad.storage import read_json_encrypted

    return [(p, read_json_encrypted(p, key)) for p in sorted(rec.glob("*_s*/session.json.enc"))]


def annotation(rec: Path, key: bytes) -> dict:
    from pad.storage import read_json_encrypted

    return read_json_encrypted(rec / "annotation.json.enc", key)


# ----- A: тривалість сеансу і невиконані виклики -----


def measure_sessions(args, key: bytes) -> dict:
    """Тривалість сеансу і частка невиконаних викликів за записами пілотного набору.

    Тривалість за протоколом запису: від початку вікна фіксації еталона (reference[0] в
    анотації) до кінця вікна «після» останнього виклику (t_end останнього виклику + after_s),
    тобто до моменту, коли SessionManager формує рішення. Оцінка для живого рушія:
    reference_s + Σ(момент виконання − початок виклику + hold_s) + n·after_s для сеансів, у
    яких виконано всі виклики (у живому сеансі виклик завершується через hold_s після
    виконання, а не через фіксовані 3 с запису).
    """
    from pad.settings import PadSettings

    live = PadSettings.from_yaml(args.config)
    rows = []
    for rec in recordings(ROOT / "data" / "recordings"):
        ann = annotation(rec, key)
        for path, r in session_records(rec, key):
            meta = r["metadata"]
            st = r.get("settings", {})
            after_s = float(st.get("after_s", 1.5))
            idx = int(meta["session_index"])
            sa = ann["sessions"][idx - 1]
            chs_ann = sa.get("challenges") or []
            chs = (r["decision"]["explanation"].get("attempts") or [[]])[0]
            r0 = float(sa["reference"][0])
            t_end_last = float(chs_ann[-1]["t_end"]) if chs_ann else float(sa["reference"][1])
            performed = [bool(c.get("performed")) for c in chs]
            est = None
            if chs and all(performed):
                est = (
                    live.reference_s
                    + len(chs) * live.after_s
                    + sum(
                        min(c["performed_at"] + live.hold_s, c["t_start"] + live.duration_s)
                        - c["t_start"]
                        for c in chs
                    )
                )
            rows.append(
                {
                    "session": path.parent.name,
                    "participant": meta["participant"],
                    "class": meta["presentation_type"],
                    "lighting": meta.get("conditions", {}).get("lighting"),
                    "reference_s": float(sa["reference"][1]) - r0,
                    "challenge_s": [
                        round(float(c["t_end"]) - float(c["t_start"]), 3) for c in chs_ann
                    ],
                    "duration_protocol_s": t_end_last + after_s - r0,
                    "duration_live_estimate_s": est,
                    "challenges": [
                        {
                            "type": c["challenge_type"],
                            "performed": bool(c.get("performed")),
                            "reaction_s": (c["performed_at"] - c["t_start"])
                            if c.get("performed_at")
                            else None,
                        }
                        for c in chs
                    ],
                }
            )

    def group(sel):
        chs = [c for r in sel for c in r["challenges"]]
        no_swipe = [c for c in chs if c["type"] != "hand_swipe"]
        by_type = {}
        for c in chs:
            d = by_type.setdefault(c["type"], {"total": 0, "not_performed": 0})
            d["total"] += 1
            d["not_performed"] += not c["performed"]
        n_np = sum(not c["performed"] for c in chs)
        n_np4 = sum(not c["performed"] for c in no_swipe)
        return {
            "sessions": len(sel),
            "duration_protocol_s": stat(r["duration_protocol_s"] for r in sel),
            "duration_live_estimate_s": stat(r["duration_live_estimate_s"] for r in sel),
            "sessions_all_performed": sum(r["duration_live_estimate_s"] is not None for r in sel),
            "sessions_with_not_performed": sum(
                any(not c["performed"] for c in r["challenges"]) for r in sel
            ),
            "challenges_total": len(chs),
            "challenges_not_performed": n_np,
            "not_performed_share": n_np / len(chs) if chs else None,
            "challenges_total_without_hand_swipe": len(no_swipe),
            "not_performed_without_hand_swipe": n_np4,
            "not_performed_share_without_hand_swipe": n_np4 / len(no_swipe) if no_swipe else None,
            "reaction_s": stat(c["reaction_s"] for c in chs),
            "by_type": by_type,
        }

    result = {
        "definition": {
            "duration_protocol_s": "від початку вікна фіксації еталона (reference[0] анотації) до кінця "
            "вікна «після» останнього виклику (t_end + after_s), коли формується рішення",
            "duration_live_estimate_s": "reference_s + Σ(min(performed_at + hold_s, t_start + duration_s) − "
            "t_start) + n·after_s за налаштуваннями configs/pad.yaml; лише для "
            "сеансів, у яких виконано всі виклики; повтори не моделюються",
            "not_performed": "виклик, для якого правило виконання (Challenge.is_performed) не спрацювало "
            "у вікні виклику запису (поле performed у session.json)",
        },
        "source": "data/recordings/*/annotation.json.enc і *_sNN/session.json.enc (розшифровано в пам'яті)",
        "live_settings": {
            k: getattr(live, k)
            for k in (
                "reference_s",
                "hold_s",
                "after_s",
                "duration_s",
                "challenge_count",
                "session_timeout_s",
            )
        },
        "all": group(rows),
        "bona_fide": group([r for r in rows if r["class"] == "bona_fide"]),
        "attack": group([r for r in rows if r["class"] == "attack"]),
        "sessions": rows,
    }
    return result


# ----- відтворення записаних сеансів (B, C) -----


class AnnotationGenerator:
    """Генератор викликів, що повертає виклики анотації запису (замість випадкових)."""

    def __init__(self, settings):
        self.settings = settings
        self.challenges: list[dict] = []

    def generate(self, n=None, types=None, previous=None):
        from pad.offline import challenge_from_annotation

        return [challenge_from_annotation(ch, self.settings) for ch in self.challenges]


def replay_settings(base, ann_session: dict):
    """Налаштування відтворення: як у configs/pad.yaml, але з таймінгом протоколу запису.

    Віддалений запис має фіксовані виклики по 3 с з паузою after_s між ними і вікно еталона
    1,5 с, тому reference_s = вікну еталона анотації, тривалість виклику – з анотації, а
    hold_s великий, щоб виклик тривав увесь інтервал запису і виклики SessionManager
    збігалися з тим, що робив учасник. Повтори вимкнено: у записі їх немає.
    """
    from pad.settings import CHALLENGE_TYPES, PadSettings

    d = base.to_dict()
    r0, r1 = ann_session["reference"]
    d.update(
        challenge_types=list(CHALLENGE_TYPES),
        challenge_count=len(ann_session["challenges"]),
        duration_s=3.0,
        max_retries=0,
        reference_s=float(r1) - float(r0),
        hold_s=60.0,
    )
    return PadSettings.from_dict(d)


class Video:
    """Зашифроване відео запису, розшифроване і декодоване в пам'яті (pad/review.py)."""

    def __init__(self, rec: Path, key: bytes):
        from pad.review import _open, video_file
        from pad.storage import read_encrypted

        self.times = json.loads(read_encrypted(rec / "frame_times.json.enc", key).decode("utf-8"))
        from pad.storage import read_encrypted_buffer

        self.buf = read_encrypted_buffer(video_file(rec), key)
        self.cap, self.reader = _open(self.buf)
        self.i = 0  # номер наступного кадру

    def seek(self, index: int) -> None:
        """Перехід до кадру index: назад – повторним відкриттям буфера, вперед – grab()."""
        from pad.review import _close, _open

        if index == self.i:
            return
        if index < self.i:
            _close(self.cap, self.reader)
            self.cap, self.reader = _open(self.buf)
            self.i = 0
        while self.i < index and self.cap.grab():
            self.i += 1

    def index_at(self, t: float) -> int:
        return next((i for i, v in enumerate(self.times) if v >= t), len(self.times))

    def grab(self) -> bool:
        ok = self.cap.grab()
        self.i += 1
        return ok

    def read(self):
        ok, frame = self.cap.read()
        self.i += 1
        return frame if ok else None

    def close(self) -> None:
        from pad.review import _close

        _close(self.cap, self.reader)
        del self.buf


def to_720p(frame):
    h, w = frame.shape[:2]
    if (w, h) != (1280, 720):
        frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_LINEAR)
    return frame


def replay(
    video: Video,
    ann_session: dict,
    pipeline,
    manager,
    enrolled,
    identity_threshold,
    realtime: bool = True,
    pad: bool = True,
) -> dict:
    """Відтворює один сеанс запису через FramePipeline і SessionManager.on_frame.

    realtime=True: кадр з міткою часу t обробляється, лише якщо обробка попереднього кадру вже
    закінчилася (t ≥ t_попереднього + час його обробки), інакше пропускається, як кадри камери,
    що надійшли, поки сервер зайнятий. realtime=False: обробляються всі кадри поспіль.
    pad=False: лише детекція і ембединг (без MediaPipe і SessionManager) для порівняння.
    """
    from pad.server import needs_hands

    chs = ann_session["challenges"]
    t_begin = float(ann_session["reference"][0])
    t_stop = float(chs[-1]["t_end"]) + manager.settings.after_s + 1.0
    s = (
        manager.start_session("claimed", "tz-measure", enrolled, identity_threshold)
        if pad
        else None
    )
    video.seek(video.index_at(t_begin))
    busy_until = -math.inf
    frames = []
    dropped = 0
    resized = False
    dec = None
    while video.i < len(video.times):
        t = float(video.times[video.i])
        if t > t_stop:
            break
        if realtime and t < busy_until:
            video.grab()
            dropped += 1
            continue
        t0 = time.perf_counter()
        frame = video.read()
        if frame is None:
            break
        if frame.shape[1] != 1280 or frame.shape[0] != 720:
            resized = True
            frame = to_720p(frame)
        decode_ms = (time.perf_counter() - t0) * 1000
        if pad:
            active = not s.state.is_final
            hands = active and needs_hands(s)
            data, timings = pipeline.process(
                frame, t, landmarks=True, hands=hands, target=s.enrolled if active else None
            )
            tp = time.perf_counter()
            manager.on_frame(s.id, data)
            session_ms = (time.perf_counter() - tp) * 1000
        else:
            hands = False
            data, timings = pipeline.process(frame, t, landmarks=False, hands=False)
            session_ms = 0.0
        frame_ms = timings["total_ms"] + session_ms
        proc_ms = decode_ms + frame_ms
        busy_until = t + proc_ms / 1000.0
        frames.append(
            {
                "t": t,
                "decode_ms": decode_ms,
                "frame_ms": frame_ms,
                "session_ms": session_ms,
                "pad_ms": timings["landmarks_ms"] + session_ms if pad else 0.0,
                "hands": hands,
                **timings,
            }
        )
        if pad and s.state.is_final:
            dec = {
                "t_frame": t,
                "proc_ms": proc_ms,
                "decode_ms": decode_ms,
                "pipeline_ms": timings["total_ms"],
                "on_frame_ms": session_ms,
            }
            break
    out = {"frames": frames, "dropped": dropped, "resized_to_720p": resized}
    if not pad:
        return out
    d = s.decision.to_dict() if s.decision is not None else None
    expl = d["explanation"] if d else {}
    attempts = expl.get("attempts") or []
    ends = [c["t_end"] for a in attempts for c in a if c.get("t_end") is not None]
    t_end_last = max(ends) if ends else None
    out.update(
        {
            "decision": d["decision"] if d else None,
            "score": d["score"] if d else None,
            "reason": expl.get("reason"),
            "identity_similarity": s.identity_similarity,
            "performed": [bool(c.get("performed")) for a in attempts for c in a],
            "duration_s": expl.get("duration_s"),
            "decision_compute_ms": s.decision_latency_ms,
        }
    )
    if dec is not None and t_end_last is not None and d["decision"] in ("bona_fide", "attack"):
        window_end = t_end_last + manager.settings.after_s
        out["latency"] = {
            "t_end_last": t_end_last,
            "decision_frame_t": dec["t_frame"],
            "after_last_challenge_s": dec["t_frame"] - t_end_last,  # як server.py (_finish)
            "frame_wait_after_window_s": dec["t_frame"] - window_end,
            "decision_frame_proc_ms": dec["proc_ms"],
            "decision_frame_pipeline_ms": dec["pipeline_ms"],
            "decision_frame_decode_ms": dec["decode_ms"],
            "final_on_frame_ms": dec["on_frame_ms"],
            "window_end_to_decision_s": dec["t_frame"] - window_end + dec["proc_ms"] / 1000.0,
            "last_challenge_end_to_decision_s": dec["t_frame"]
            - t_end_last
            + dec["proc_ms"] / 1000.0,
        }
    return out


def enrolled_embedding(person: str, key: bytes):
    from pad.storage import find_embedding, load_embedding

    path = find_embedding(ROOT / "data" / "enrolled" / f"{person}.npy")
    return load_embedding(path, key) if path is not None else None


def pick_sessions(key: bytes, participants: set[str] | None) -> list[tuple[Path, dict, int, dict]]:
    """(запис, анотація, номер сеансу, метадані) для всіх сеансів набору або лише вказаних учасників."""
    items = []
    for rec in recordings(ROOT / "data" / "recordings"):
        ann = annotation(rec, key)
        if participants and ann["participant"] not in participants:
            continue
        for _, r in session_records(rec, key):
            items.append((rec, ann, int(r["metadata"]["session_index"]), r["metadata"]))
    return items


def measure_latency(args, key: bytes) -> dict:
    """B: затримка рішення після останнього виклику на записаних сеансах (реальний час)."""
    from pad.session import SessionManager
    from pad.settings import PadSettings

    cfg = load_cfg(args.config)
    pipeline, base_manager = build(cfg)
    base = PadSettings.from_dict(cfg.get("pad", {}))
    id_threshold = float(cfg.get("monitoring", {}).get("threshold", 0.5))
    items = pick_sessions(key, set(args.participants.split(",")) if args.participants else None)
    if args.limit:
        rng = random.Random(SEED)
        bona = [x for x in items if x[3]["presentation_type"] == "bona_fide"]
        atk = [x for x in items if x[3]["presentation_type"] == "attack"]
        items = sorted(
            rng.sample(bona, min(len(bona), args.limit // 2))
            + rng.sample(atk, min(len(atk), args.limit - args.limit // 2)),
            key=lambda x: (str(x[0]), x[2]),
        )
    results = []
    by_rec: dict[Path, list] = {}
    for it in items:
        by_rec.setdefault(it[0], []).append(it)
    for rec, its in by_rec.items():
        video = Video(rec, key)
        try:
            for _, ann, idx, meta in sorted(its, key=lambda x: x[2]):
                sa = ann["sessions"][idx - 1]
                settings = replay_settings(base, sa)
                gen = AnnotationGenerator(settings)
                gen.challenges = sa["challenges"]
                manager = SessionManager(
                    base_manager.classifier,
                    settings,
                    verifier=base_manager.verifier,
                    generator=gen,
                )
                claimed = meta.get("claimed_identity") or meta["participant"]
                enrolled = enrolled_embedding(claimed, key)
                t0 = time.perf_counter()
                r = replay(video, sa, pipeline, manager, enrolled, id_threshold, realtime=True)
                wall = time.perf_counter() - t0
                fr = r.pop("frames")
                r.update(
                    {
                        "session": f"{rec.name}_s{idx:02d}",
                        "class": meta["presentation_type"],
                        "participant": meta["participant"],
                        "claimed": claimed,
                        "processed_frames": len(fr),
                        "wall_s": wall,
                        "frame_ms_mean": statistics.fmean(x["frame_ms"] for x in fr)
                        if fr
                        else None,
                        "pad_ms_mean": statistics.fmean(x["pad_ms"] for x in fr) if fr else None,
                        "processed_fps": (len(fr) / (fr[-1]["t"] - fr[0]["t"]))
                        if len(fr) > 1
                        else None,
                    }
                )
                results.append(r)
                lat = r.get("latency")
                print(
                    f"{r['session']}: {r['decision']} ({r.get('reason') or ''}) "
                    + (
                        f"після виклику {lat['last_challenge_end_to_decision_s']:.3f} с"
                        if lat
                        else ""
                    )
                )
        finally:
            video.close()
    decided = [r for r in results if r.get("latency")]

    def lat_stats(sel):
        return {
            k: stat(r["latency"][k] for r in sel)
            for k in (
                "last_challenge_end_to_decision_s",
                "window_end_to_decision_s",
                "after_last_challenge_s",
                "frame_wait_after_window_s",
                "decision_frame_proc_ms",
                "decision_frame_pipeline_ms",
                "final_on_frame_ms",
            )
        } | {"decision_compute_ms": stat(r["decision_compute_ms"] for r in sel), "n": len(sel)}

    from collections import Counter

    return {
        "definition": {
            "last_challenge_end_to_decision_s": "від кінця останнього виклику (t_end у SessionManager) до "
            "моменту, коли рішення готове: мітка часу кадру, на якому "
            "сформовано рішення, − t_end + час обробки цього кадру",
            "window_end_to_decision_s": "від кінця вікна «після» (t_end + after_s) до готового рішення: "
            "очікування наступного кадру + його обробка (декодування, детекція, "
            "Face Mesh, ембединг, обчислення ознак і класифікація)",
            "decision_compute_ms": "SessionManager.decide: класифікація всіх викликів сеансу",
            "final_on_frame_ms": "SessionManager.on_frame на кадрі рішення: ознаки останнього виклику + decide",
            "pacing": "реальний час: кадр з міткою t обробляється, лише якщо обробка попереднього кадру "
            "закінчилася до t, інакше пропускається",
        },
        "replay_settings": "configs/pad.yaml, крім таймінгу протоколу запису: reference_s = вікну "
        "еталона анотації (1,5 с), виклики по 3 с з анотації, hold_s = 60 (виклик триває "
        "весь інтервал запису), max_retries = 0; перевірка 1:1 з порогом "
        f"{id_threshold}; конвеєр як у serve.py (2 кисті, 3 обличчя)",
        "sessions_replayed": len(results),
        "outcomes": dict(
            Counter(
                f"{r['class']}:{r['decision']}" + (f":{r['reason']}" if r.get("reason") else "")
                for r in results
            )
        ),
        "decided": lat_stats(decided),
        "decided_bona_fide": lat_stats([r for r in decided if r["class"] == "bona_fide"]),
        "decided_attack": lat_stats([r for r in decided if r["class"] == "attack"]),
        "replay_duration_s_decided": stat(r["duration_s"] for r in decided),
        "processed_fps": stat(r["processed_fps"] for r in results),
        "sessions": results,
    }


def measure_fps(args, key: bytes) -> dict:
    """C: FPS 1280×720 під час верифікації (модуль увімкнено) і витрати модуля на кадр, лише P03."""
    from pad.server import PadService, SessionRequest, StreamConnection
    from pad.session import SessionManager
    from pad.settings import PadSettings

    cfg = load_cfg(args.config)
    pipeline, base_manager = build(cfg)
    base = PadSettings.from_dict(cfg.get("pad", {}))
    id_threshold = float(cfg.get("monitoring", {}).get("threshold", 0.5))
    items = [x for x in pick_sessions(key, {P03}) if x[3]["presentation_type"] == "bona_fide"]
    if args.limit:
        items = items[: args.limit]
    enrolled = enrolled_embedding(P03, key)
    module, baseline, server = [], [], []
    session_meta = []
    meters = {"module": CpuMeter(), "baseline": CpuMeter(), "server": CpuMeter()}
    tmp = Path(tempfile.mkdtemp(prefix="frs_tz_fps_", dir=args.tmp))
    try:
        for rec in sorted({x[0] for x in items}):
            video = Video(rec, key)
            try:
                for _, ann, idx, meta in sorted(
                    [x for x in items if x[0] == rec], key=lambda x: x[2]
                ):
                    sa = ann["sessions"][idx - 1]
                    settings = replay_settings(base, sa)
                    gen = AnnotationGenerator(settings)
                    gen.challenges = sa["challenges"]
                    # 1) модуль: конвеєр + SessionManager, усі кадри поспіль (пропускна здатність)
                    manager = SessionManager(
                        base_manager.classifier,
                        settings,
                        verifier=base_manager.verifier,
                        generator=gen,
                    )
                    t0 = time.perf_counter()
                    meters["module"].start()
                    r = replay(
                        video, sa, pipeline, manager, enrolled, id_threshold, realtime=False
                    )
                    meters["module"].stop()
                    wall = time.perf_counter() - t0
                    module.extend(r["frames"])
                    session_meta.append(
                        {
                            "session": f"{rec.name}_s{idx:02d}",
                            "decision": r["decision"],
                            "reason": r.get("reason"),
                            "frames": len(r["frames"]),
                            "wall_s": wall,
                            "resized_to_720p": r["resized_to_720p"],
                        }
                    )
                    # 2) ті самі кадри без модуля: лише детекція і ембединг
                    n = len(r["frames"])
                    meters["baseline"].start()
                    b = replay(video, sa, pipeline, manager, None, None, realtime=False, pad=False)
                    meters["baseline"].stop()
                    baseline.extend(b["frames"][:n])
                    # 3) обробник кадру сервера (PadService.process_frame): JPEG 0,9 з браузера,
                    #    декодування, конвеєр, SessionManager, кадри для перегляду, JSON-відповідь
                    smanager = SessionManager(
                        base_manager.classifier,
                        settings,
                        verifier=base_manager.verifier,
                        generator=gen,
                    )
                    service = PadService(pipeline, smanager, tmp, None, cfg.get("monitoring"))
                    service.trust_client_time = True
                    service.store_embedding(P03, enrolled)  # лише в пам'яті (ключ не передано)
                    snap = service.create_session(
                        SessionRequest(claimed_person_id=P03, mode="verify")
                    )
                    conn = StreamConnection(session_id=snap["id"])
                    video.seek(video.index_at(float(sa["reference"][0])))
                    t_stop = float(sa["challenges"][-1]["t_end"]) + settings.after_s + 1.0
                    count = 0
                    meters["server"].start()
                    while video.i < len(video.times) and count < n:
                        t = float(video.times[video.i])
                        if t > t_stop:
                            break
                        frame = video.read()
                        if frame is None:
                            break
                        ok, jpeg = cv2.imencode(
                            ".jpg", to_720p(frame), [cv2.IMWRITE_JPEG_QUALITY, 90]
                        )
                        payload = jpeg.tobytes()
                        ts = time.perf_counter()
                        msg = service.process_frame(conn, t, payload)
                        json.dumps(msg, ensure_ascii=False, allow_nan=False)
                        server.append(
                            {
                                "t": t,
                                "handler_ms": (time.perf_counter() - ts) * 1000,
                                "pad_ms": msg.get("pad_ms"),
                                "jpeg_kb": len(payload) / 1024,
                            }
                        )
                        count += 1
                    meters["server"].stop()
                    session_meta[-1]["server_decision"] = (
                        service.get(snap["id"]).decision or {}
                    ).get("decision")
                    del service
            finally:
                video.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    def fps_of(ms):
        m = statistics.fmean(ms)
        return 1000.0 / m if m > 0 else None

    mod_ms = [f["frame_ms"] for f in module]
    mod_dec_ms = [f["frame_ms"] + f["decode_ms"] for f in module]
    base_ms = [f["frame_ms"] for f in baseline]
    srv_ms = [f["handler_ms"] for f in server]
    return {
        "input": "записи учасника P03 (автор, справжнє подання), 1280×720, MJPG, розшифровано в пам'яті",
        "sessions": session_meta,
        "frames_module": len(module),
        "frames_baseline": len(baseline),
        "frames_server": len(server),
        "cpu_during": {k: m.result() for k, m in meters.items()},
        "module": {
            "description": "FramePipeline.process (MTCNN, Face Mesh, Hands під час викликів з кистю, "
            "MobileFaceNet INT8) + SessionManager.on_frame; як RunStats у pad/app.py",
            "fps": fps_of(mod_ms),
            "fps_with_video_decode": fps_of(mod_dec_ms),
            "frame_ms": stat(mod_ms),
            "decode_ms": stat(f["decode_ms"] for f in module),
            "stages_ms": {
                k: stat(f[k] for f in module)
                for k in ("detect_ms", "landmarks_ms", "embed_ms", "session_ms")
            },
            "pad_overhead_ms": stat(f["pad_ms"] for f in module),
            "pad_overhead_definition": "landmarks_ms (MediaPipe Face Mesh + Hands) + SessionManager.on_frame, "
            "як pad_ms у server.py і pad_overhead_ms у pad/app.py",
            "hands_frames_share": sum(f["hands"] for f in module) / len(module)
            if module
            else None,
            "pad_overhead_ms_hands_frames": stat(f["pad_ms"] for f in module if f["hands"]),
            "pad_overhead_ms_no_hands_frames": stat(f["pad_ms"] for f in module if not f["hands"]),
        },
        "baseline_without_pad": {
            "description": "ті самі кадри: лише детекція MTCNN і ембединг (landmarks=False, без SessionManager)",
            "fps": fps_of(base_ms),
            "frame_ms": stat(base_ms),
        },
        "pad_added_ms_by_difference": (statistics.fmean(mod_ms) - statistics.fmean(base_ms))
        if base_ms
        else None,
        "server_handler": {
            "description": "PadService.process_frame + json.dumps відповіді: imdecode JPEG 0,9, конвеєр, "
            "SessionManager, кадри для перегляду, підписи облич; без мережі і браузера",
            "fps": fps_of(srv_ms) if srv_ms else None,
            "handler_ms": stat(srv_ms),
            "pad_ms": stat(f["pad_ms"] for f in server),
            "jpeg_kb": stat(f["jpeg_kb"] for f in server),
        },
    }


# ----- D: час відповіді REST API -----


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def serve(args) -> int:
    """Тимчасовий сервер для вимірювання API (запускає підкоманда api в окремому процесі)."""
    import logging

    import uvicorn

    from pad.auth import Auth, UserStore
    from pad.server import PadService, create_app, local_hosts
    from pad.storage import load_key_if_set

    logging.basicConfig(level="WARNING")
    os.environ.pop("PAD_EXAMPLE_PARTICIPANT", None)
    cfg = load_cfg(args.config)
    pipeline, manager = build(cfg)
    data = Path(args.data)
    auth = Auth(UserStore(data / "users.json"), None, data / "audit.jsonl")
    clf = cfg.get("classifier")
    service = PadService(
        pipeline,
        manager,
        str(data),
        load_key_if_set(),
        cfg.get("monitoring"),
        classifier_path=clf if clf and Path(clf).exists() else None,
    )
    app = create_app(service, allowed_hosts=local_hosts("127.0.0.1", args.port), auth=auth)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def measure_api(args, key: bytes | None) -> dict:
    import httpx

    from pad.auth import UserStore

    if not port_free(API_PORT):
        raise SystemExit(f"порт {API_PORT} зайнятий")
    tmp = Path(tempfile.mkdtemp(prefix="frs_tz_api_", dir=args.tmp))
    data = tmp / "data"
    shutil.copytree(ROOT / "data" / "demo", data)
    email = "tz-measure-admin@example.test"
    password = secrets.token_urlsafe(18) + "A9"  # лише в пам'яті цього процесу
    UserStore(data / "users.json").create(email, password, "admin")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PAD_JWT_SECRET", "PAD_EXAMPLE_PARTICIPANT")
    }
    if key is not None:
        env["PAD_DATASET_KEY"] = base64.b64encode(key).decode(
            "ascii"
        )  # дочірньому процесу, без друку
    log_file = open(tmp / "server.log", "w", encoding="utf-8")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--pad-root",
        str(args.pad_root),
        "--config",
        str(args.config),
        "_serve",
        "--data",
        str(data),
        "--port",
        str(API_PORT),
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT, cwd=str(tmp))
    base_url = f"http://127.0.0.1:{API_PORT}"
    image = (ROOT / "data" / "targets" / "T02.jpg").read_bytes()
    results: dict = {}
    try:
        deadline = time.time() + 180
        while True:
            if proc.poll() is not None:
                raise SystemExit("тимчасовий сервер завершився під час запуску")
            try:
                if httpx.get(base_url + "/api/auth/providers", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.time() > deadline:
                raise SystemExit("тимчасовий сервер не відповів за 180 с")
            time.sleep(0.5)

        def client() -> httpx.Client:
            return httpx.Client(base_url=base_url, timeout=60)

        with client() as c:
            r = c.post("/api/auth/login", json={"email": email, "password": password})
            r.raise_for_status()
            token = r.json()["token"]
        auth_h = {"Authorization": f"Bearer {token}"}

        def timed(c: httpx.Client, method: str, url: str, **kw) -> tuple[float, int]:
            t0 = time.perf_counter()
            resp = c.request(method, url, **kw)
            resp.read()
            return (time.perf_counter() - t0) * 1000, resp.status_code

        def summarize(samples):
            ms = [m for m, _ in samples]
            codes: dict = {}
            for _, code in samples:
                codes[str(code)] = codes.get(str(code), 0) + 1
            return {**stat(ms), "status_codes": codes}

        # сеанс для GET /api/sessions/{id}
        with client() as c:
            c.headers.update(auth_h)
            c.post(
                "/api/participants/TZ000/image",
                content=image,
                headers={"Content-Type": "image/jpeg"},
            )
            sid = c.post(
                "/api/sessions", json={"claimed_person_id": "TZ000", "mode": "verify"}
            ).json()["id"]
            c.post(f"/api/sessions/{sid}/cancel")

        gets = {
            "GET /api/persons": "/api/persons",
            "GET /api/incidents": "/api/incidents",
            "GET /api/settings": "/api/settings",
            "GET /api/recordings": "/api/recordings",
            "GET /api/dashboard": "/api/dashboard",
            "GET /api/stats": "/api/stats",
            "GET /api/monitor": "/api/monitor",
            "GET /api/sessions/{id}": f"/api/sessions/{sid}",
        }
        n = args.requests
        seq: dict = {}
        with client() as c:
            c.headers.update(auth_h)
            for name, url in gets.items():
                for _ in range(5):  # прогрів, не враховується
                    c.get(url)
                seq[name] = summarize([timed(c, "GET", url) for _ in range(n)])
            put = []
            for i in range(n + 5):
                s = timed(
                    c, "PUT", "/api/settings", json={"pad_threshold": 0.55 if i % 2 else 0.5}
                )
                if i >= 5:
                    put.append(s)
            c.put("/api/settings", json={"reset": True})
            seq["PUT /api/settings"] = summarize(put)
            enroll = [
                timed(
                    c,
                    "POST",
                    f"/api/participants/TZ{i:03d}/image",
                    content=image,
                    headers={"Content-Type": "image/jpeg"},
                )
                for i in range(1, n + 1)
            ]
            seq["POST /api/participants/{id}/image"] = summarize(enroll)
            start, cancel = [], []
            for i in range(n):
                t0 = time.perf_counter()
                resp = c.post(
                    "/api/sessions",
                    json={"claimed_person_id": f"TZ{1 + i % n:03d}", "mode": "verify"},
                )
                start.append(((time.perf_counter() - t0) * 1000, resp.status_code))
                if resp.status_code == 200:
                    cancel.append(timed(c, "POST", f"/api/sessions/{resp.json()['id']}/cancel"))
            seq["POST /api/sessions"] = summarize(start)
            seq["POST /api/sessions/{id}/cancel"] = summarize(cancel)
            logins = []
            with client() as lc:
                for _ in range(n):
                    logins.append(
                        timed(
                            lc,
                            "POST",
                            "/api/auth/login",
                            json={"email": email, "password": password},
                        )
                    )
            seq["POST /api/auth/login"] = summarize(logins)
        results["sequential_1_client"] = seq

        # 10 одночасних клієнтів
        def run_clients(k: int, per_client: int, job) -> dict:
            samples: dict = {}
            lock = threading.Lock()
            barrier = threading.Barrier(k)

            def worker(w: int):
                with client() as c:
                    c.headers.update(auth_h)
                    barrier.wait()
                    for j in range(per_client):
                        name, method, url, kw = job(w, j)
                        res = timed(c, method, url, **kw)
                        with lock:
                            samples.setdefault(name, []).append(res)

            threads = [threading.Thread(target=worker, args=(w,)) for w in range(k)]
            t0 = time.perf_counter()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            wall = time.perf_counter() - t0
            total = sum(len(v) for v in samples.values())
            return {
                "clients": k,
                "requests": total,
                "wall_s": wall,
                "throughput_rps": total / wall,
                "endpoints": {name: summarize(v) for name, v in samples.items()},
                "all": summarize([x for v in samples.values() for x in v]),
            }

        names = list(gets)
        conc = {}
        per = max(1, math.ceil(n * len(names) / 10))
        conc["GET"] = run_clients(
            10,
            per,
            lambda w, j: (
                names[(w + j) % len(names)],
                "GET",
                gets[names[(w + j) % len(names)]],
                {},
            ),
        )
        conc["PUT /api/settings"] = run_clients(
            10,
            math.ceil(n / 10),
            lambda w, j: (
                "PUT /api/settings",
                "PUT",
                "/api/settings",
                {"json": {"pad_threshold": 0.55 if (w + j) % 2 else 0.5}},
            ),
        )
        with client() as c:
            c.headers.update(auth_h)
            c.put("/api/settings", json={"reset": True})
        conc["POST /api/participants/{id}/image"] = run_clients(
            10,
            math.ceil(n / 10),
            lambda w, j: (
                "POST /api/participants/{id}/image",
                "POST",
                f"/api/participants/TC{w:02d}{j:03d}/image",
                {"content": image, "headers": {"Content-Type": "image/jpeg"}},
            ),
        )
        conc["POST /api/auth/login"] = run_clients(
            10,
            math.ceil(n / 10),
            lambda w, j: (
                "POST /api/auth/login",
                "POST",
                "/api/auth/login",
                {"json": {"email": email, "password": password}},
            ),
        )
        results["concurrent_10_clients"] = conc
        results["notes"] = [
            "сервер uvicorn (1 процес) на 127.0.0.1:8006 з копією data/demo у тимчасовій теці, "
            "клієнт httpx на тому самому ПК; кадри відеопотоку під час вимірювання не надходили",
            "POST /api/sessions вимірювався послідовно: сервер допускає лише одну активну перевірку на "
            "робоче місце (409 для другої), тому після кожного створення сеанс скасовувався",
            "POST /api/participants/{id}/image: синтетичне обличчя data/targets/T02.jpg, детекція і ембединг "
            "фото, еталон шифрується в копії data/demo",
            "POST /api/auth/login: bcrypt cost 12 (pad/auth.py), тимчасовий обліковий запис адміністратора",
            "ключ набору даних "
            + ("передано" if key is not None else "не передано")
            + " серверу через змінну середовища дочірнього процесу",
        ]
        results["image_bytes"] = len(image)
        results["requests_per_endpoint"] = n
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        log_file.close()
        shutil.rmtree(tmp, ignore_errors=True)
        results["server_stopped"] = proc.poll() is not None
        results["temp_copy_removed"] = not tmp.exists()
    return results


# ----- summary.md -----


def fmt(x, digits: int = 1) -> str:
    if x is None:
        return "–"
    return f"{x:.{digits}f}".replace(".", ",")


def pct(x) -> str:
    return "–" if x is None else fmt(100 * x, 1) + " %"


def make_summary(out: Path) -> Path:
    def load(name):
        p = out / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    env, a, b, c, d = (
        load(n)
        for n in ("env.json", "A_sessions.json", "B_latency.json", "C_fps.json", "D_api.json")
    )
    rows = []

    def row(name, req, measured, ok, cond):
        rows.append(f"| {name} | {req} | {measured} | {ok} | {cond} |")

    if a:
        for cls, ua in (("bona_fide", "справжні"), ("attack", "атаки")):
            g = a[cls]
            s = g["duration_protocol_s"]
            row(
                f"Середня тривалість сеансу верифікації, {ua}",
                "обчислити (ТЗ, розд. 7); сеанс ≤ 20 с",
                f"{fmt(s['mean'], 2)} с (СКВ {fmt(s['sd'], 2)}, {fmt(s['min'], 2)}–{fmt(s['max'], 2)}), "
                f"n = {s['n']}",
                "так" if s["max"] <= 20 else "ні",
                "записи пілотного набору; від початку вікна еталона до кінця вікна «після» останнього "
                "виклику; виклики по 3 с за протоколом запису",
            )
            e = g["duration_live_estimate_s"]
            if e:
                row(
                    f"Оцінка тривалості для живого сеансу, {ua}",
                    "сеанс ≤ 20 с",
                    f"{fmt(e['mean'], 2)} с (СКВ {fmt(e['sd'], 2)}, {fmt(e['min'], 2)}–{fmt(e['max'], 2)}), "
                    f"n = {e['n']}",
                    "так" if e["max"] <= 20 else "ні",
                    "лише сеанси з усіма виконаними викликами; виклик закінчується через hold_s = 0,5 с після "
                    "виконання; розрахунок, не живий сеанс",
                )
            row(
                f"Частка невиконаних викликів, {ua}",
                "обчислити (ТЗ, розд. 7)",
                f"{g['challenges_not_performed']} з {g['challenges_total']} ({pct(g['not_performed_share'])}); "
                f"без «провести рукою» {g['not_performed_without_hand_swipe']} з "
                f"{g['challenges_total_without_hand_swipe']} ({pct(g['not_performed_share_without_hand_swipe'])})",
                "обчислено",
                "поле performed у session.json, 5 типів викликів пілоту",
            )
    if b and b["decided"]["n"]:
        L = b["decided"]
        tot, win = L["last_challenge_end_to_decision_s"], L["window_end_to_decision_s"]
        row(
            "Затримка рішення після кінця останнього виклику",
            "≤ 2 с, з них 1,5 с вікно спостереження",
            f"середнє {fmt(tot['mean'], 3)} с, медіана {fmt(tot['median'], 3)} с, макс. {fmt(tot['max'], 3)} с "
            f"(n = {L['n']})",
            "так" if tot["max"] <= 2.0 else "ні",
            f"відтворення {b['sessions_replayed']} записаних сеансів через FramePipeline і SessionManager "
            "у реальному часі",
        )
        row(
            "Обчислення від кінця вікна «після» до рішення",
            "≤ 0,5 с (2 с − 1,5 с)",
            f"середнє {fmt(1000 * win['mean'], 0)} мс, медіана {fmt(1000 * win['median'], 0)} мс, "
            f"макс. {fmt(1000 * win['max'], 0)} мс; з них decide {fmt(L['decision_compute_ms']['mean'], 2)} мс",
            "так" if win["max"] <= 0.5 else "ні",
            "очікування наступного кадру + обробка кадру рішення (декодування, конвеєр, ознаки, класифікація)",
        )
    if c:
        m, srv = c["module"], c["server_handler"]
        cpu = env["cpu"] if env else ""
        load = c.get("cpu_during", {}).get("module", {})
        cond = (
            f"{cpu}, без GPU; {c['frames_module']} кадрів {len(c['sessions'])} сеансів P03 поспіль; Hands лише "
            f"під час викликів з кистю ({pct(m['hands_frames_share'])} кадрів); завантаження CPU усіма "
            f"процесами {fmt(load.get('cpu_busy_all_processes_percent'))} %, з них цим процесом "
            f"{fmt(load.get('cpu_this_process_percent'))} %"
        )
        measured = (
            f"модуль: {fmt(m['fps'])} кадрів/с (кадр {fmt(m['frame_ms']['mean'])} мс, медіана "
            f"{fmt(m['frame_ms']['median'])} мс); з декодуванням відео {fmt(m['fps_with_video_decode'])}; "
            f"обробник кадру сервера (JPEG, перегляд, відповідь) {fmt(srv['fps'])} кадрів/с"
        )
        row(
            "Частота обробки кадрів під час верифікації, 1280×720",
            "≥ 10 кадрів/с на мінімальній конфігурації (Intel Core i5-8400, без GPU)",
            measured,
            "так"
            if m["fps"] >= 10 and (srv["fps"] or 0) >= 10
            else ("так для модуля, ні для обробника сервера" if m["fps"] >= 10 else "ні"),
            cond,
        )
        row(
            "Частота обробки кадрів під час верифікації",
            "≥ 15 кадрів/с на рекомендованій конфігурації (Intel Core i7-10700)",
            f"{fmt(m['fps'])} кадрів/с на {cpu}",
            "не перевірено (такого ПК немає); на цьому ПК " + ("так" if m["fps"] >= 15 else "ні"),
            "ті самі вимірювання; i5-8265U слабший за обидві конфігурації ТЗ",
        )
        o = m["pad_overhead_ms"]
        row(
            "Додаткові витрати модуля виявлення атак на кадр",
            "≤ 30 мс у середньому",
            f"середнє {fmt(o['mean'])} мс, медіана {fmt(o['median'])} мс, p95 {fmt(o['p95'])} мс; за різницею з "
            f"конвеєром без модуля {fmt(c['pad_added_ms_by_difference'])} мс",
            "так" if o["mean"] <= 30 else "ні",
            "MediaPipe Face Mesh + Hands + SessionManager.on_frame на тих самих кадрах P03; на кадрах з Hands "
            f"{fmt((m.get('pad_overhead_ms_hands_frames') or {}).get('mean'))} мс, без Hands "
            f"{fmt((m.get('pad_overhead_ms_no_hands_frames') or {}).get('mean'))} мс",
        )
    if d:
        seq, conc = d["sequential_1_client"], d["concurrent_10_clients"]
        gets = {k: v for k, v in seq.items() if k.startswith("GET")}
        worst_med = max(v["median"] for v in gets.values())
        worst_p95 = max(v["p95"] for v in gets.values())
        worst_max = max(v["max"] for v in gets.values())
        row(
            "Час відповіді GET, 1 клієнт",
            "≤ 200 мс",
            f"медіана {fmt(min(v['median'] for v in gets.values()))}–{fmt(worst_med)} мс, p95 до "
            f"{fmt(worst_p95)} мс, макс. {fmt(worst_max)} мс",
            "так" if worst_max <= 200 else "ні",
            f"{len(gets)} кінцевих точок по {d['requests_per_endpoint']} запитів",
        )
        g10 = conc["GET"]["endpoints"]
        row(
            "Час відповіді GET, 10 одночасних клієнтів",
            "≤ 200 мс",
            f"медіана {fmt(min(v['median'] for v in g10.values()))}–{fmt(max(v['median'] for v in g10.values()))} мс, "
            f"p95 до {fmt(max(v['p95'] for v in g10.values()))} мс, макс. {fmt(max(v['max'] for v in g10.values()))} мс",
            "так"
            if max(v["max"] for v in g10.values()) <= 200
            else ("так за p95" if max(v["p95"] for v in g10.values()) <= 200 else "ні"),
            f"{conc['GET']['requests']} запитів",
        )
        for name in (
            "PUT /api/settings",
            "POST /api/sessions",
            "POST /api/participants/{id}/image",
            "POST /api/auth/login",
        ):
            v = seq.get(name)
            if not v:
                continue
            row(
                f"Час відповіді {name}, 1 клієнт",
                "≤ 500 мс",
                f"медіана {fmt(v['median'])} мс, p95 {fmt(v['p95'])} мс, макс. {fmt(v['max'])} мс",
                "так" if v["max"] <= 500 else ("так за p95" if v["p95"] <= 500 else "ні"),
                f"n = {v['n']}",
            )
            cv = conc.get(name)
            if cv:
                e = cv["endpoints"][name]
                row(
                    f"Час відповіді {name}, 10 одночасних клієнтів",
                    "≤ 500 мс",
                    f"медіана {fmt(e['median'])} мс, p95 {fmt(e['p95'])} мс, макс. {fmt(e['max'])} мс",
                    "так" if e["max"] <= 500 else ("так за p95" if e["p95"] <= 500 else "ні"),
                    f"n = {e['n']}",
                )

    lines = ["# Вимірювання показників ТЗ", ""]
    if env:
        lines += [
            f"Дата: {env['measured_at'][:10]}. ПК: {env['cpu']}, {env['logical_cpus']} логічних ядер, "
            f"ОЗП {fmt(env['ram_gib'])} ГіБ, {env['os']}, живлення: {env['power']}. Python {env['python']}, "
            f"onnxruntime {env['onnxruntime']} (CPUExecutionProvider), OpenCV {env['opencv']}, "
            f"MediaPipe {env['mediapipe']}. GPU не використовувався.",
            "",
        ]
    lines += [
        "| Показник | Вимога ТЗ | Виміряно | Виконано/ні | Умови |",
        "|---|---|---|---|---|",
        *rows,
        "",
    ]
    notes = []
    if a:
        notes.append(
            "Тривалість за записами майже однакова (СКВ кілька сотих секунди), бо віддалений запис мав "
            "фіксований протокол: еталон 1,5 с, три виклики по 3 с, паузи 1,5 с. Живий сеанс закінчує "
            "виклик через 0,5 с після виконання, тому рядок «оцінка для живого сеансу» розрахований за "
            "моментами виконання з тих самих записів; повтори після невиконаного виклику в оцінку не "
            "входять."
        )
    if b:
        notes.append(
            f"Затримка рішення: відтворено {b['sessions_replayed']} сеансів, рішення (справжнє подання або "
            f"атака) сформовано в {b['decided']['n']}, решта закінчилися «не пройдено» на невиконаному "
            "виклику, як і в записі; для них затримки після останнього виклику немає. Таймінг сеансу "
            "взято з протоколу запису (див. replay_settings у B_latency.json)."
        )
    if c:
        notes.append(
            "Частоту кадрів виміряно без браузера і мережі. У живому сеансі вебінтерфейсу частота нижча "
            "на час стиснення JPEG у браузері і передавання кадру."
        )
    if d:
        notes.append(
            "API: один процес uvicorn на 127.0.0.1:8006 з копією data/demo, клієнти httpx на тому самому "
            "ПК; кадри відеопотоку під час вимірювання не надходили. POST /api/sessions виміряно лише "
            "з 1 клієнтом, бо сервер допускає одну активну перевірку на робоче місце."
        )
    if notes:
        lines += ["Примітки:", "", *[f"- {n}" for n in notes], ""]
    lines += [
        "Первинні дані: `env.json`, `A_sessions.json`, `B_latency.json`, `C_fps.json`, `D_api.json` у цій "
        "теці. Скрипт: `scripts/measure_tz.py` (підкоманди env, sessions, latency, fps, api, summary).",
        "",
    ]
    path = out / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"записано {path}")
    return path


# ----- запуск -----


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pad-root", type=Path, default=ROOT, help="тека з pad/ і configs/")
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML (за замовчуванням <pad-root>/configs/pad.yaml)",
    )
    ap.add_argument(
        "--out", type=Path, default=ROOT / "runs" / f"tz_measure_{date.today():%Y-%m-%d}"
    )
    ap.add_argument(
        "--tmp", default=None, help="тека для тимчасових копій (за замовчуванням системна)"
    )
    ap.add_argument("--requests", type=int, default=60, help="запитів на кінцеву точку (D)")
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="B: скільки сеансів (порівну класів); C: скільки перших сеансів P03; 0 – усі",
    )
    ap.add_argument(
        "--participants", default="", help="B: псевдоніми через кому (за замовчуванням усі)"
    )
    ap.add_argument(
        "cmd", choices=["env", "sessions", "latency", "fps", "api", "summary", "all", "_serve"]
    )
    ap.add_argument("--data", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=API_PORT, help=argparse.SUPPRESS)
    args = ap.parse_args()
    args.pad_root = args.pad_root.resolve()
    args.config = (args.config or args.pad_root / "configs" / "pad.yaml").resolve()
    setup_path(args.pad_root)
    import logging

    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING"))
    if args.cmd == "_serve":
        return serve(args)

    out = args.out
    todo = (
        ["env", "sessions", "latency", "fps", "api", "summary"]
        if args.cmd == "all"
        else [args.cmd]
    )
    key = dataset_key() if any(t in todo for t in ("sessions", "latency", "fps", "api")) else None
    if key is None and any(t in todo for t in ("sessions", "latency", "fps")):
        raise SystemExit(
            "немає ключа набору даних (PAD_DATASET_KEY або файл ключа): записи не прочитати"
        )
    for t in todo:
        t0 = time.perf_counter()
        meter = CpuMeter().start()
        if t == "env":
            write_json(out, "env.json", env_info())
        elif t == "sessions":
            write_json(out, "A_sessions.json", {"env": env_info(), **measure_sessions(args, key)})
        elif t == "latency":
            res = measure_latency(args, key)
            write_json(
                out,
                "B_latency.json",
                {"env": env_info(), "cpu_during": meter.stop().result(), **res},
            )
        elif t == "fps":
            res = measure_fps(args, key)
            write_json(
                out,
                "C_fps.json",
                {"env": env_info(), "cpu_during_all": meter.stop().result(), **res},
            )
        elif t == "api":
            res = measure_api(args, key)
            write_json(
                out, "D_api.json", {"env": env_info(), "cpu_during": meter.stop().result(), **res}
            )
        elif t == "summary":
            make_summary(out)
        print(f"{t}: {time.perf_counter() - t0:.0f} с")
    return 0


if __name__ == "__main__":
    sys.exit(main())
