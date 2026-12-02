"""Системний журнал сервера у форматі JSON (ТЗ, п. 4.2.4).

Одна подія на рядок у файлі logs/frs-pad.log; файл змінюється щодоби опівночі,
зберігаються останні 30 файлів. Рівень задається змінною середовища LOG_LEVEL
(типово INFO; невідоме значення – INFO з попередженням у журналі), каталог – PAD_LOG_DIR.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

KEEP_DAYS = 30
log = logging.getLogger(__name__)


def env_log_level() -> tuple[str, str | None]:
    """Рівень зі змінної LOG_LEVEL і нерозпізнане значення (None, якщо рівень відомий)."""
    raw = os.environ.get("LOG_LEVEL", "").strip()
    value = raw.upper() or "INFO"
    if isinstance(logging.getLevelName(value), int):  # DEBUG, INFO, WARNING, ERROR, CRITICAL
        return value, None
    return "INFO", raw


def warn_unknown_level(raw: str | None) -> None:
    """Попередження про невідоме значення LOG_LEVEL (сервер працює далі з рівнем INFO)."""
    if raw is not None:
        log.warning(
            "невідомий рівень журналу LOG_LEVEL=%r, використовується INFO "
            "(можливі: DEBUG, INFO, WARNING, ERROR, CRITICAL)",
            raw,
        )


class JsonFormatter(logging.Formatter):
    """Подія журналу як JSON-об'єкт: час, рівень, модуль, повідомлення і, якщо є, виняток."""

    def format(self, record: logging.LogRecord) -> str:
        """Подія журналу одним рядком JSON."""
        entry = {
            "time": datetime.fromtimestamp(record.created).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def setup_json_log(log_dir: str | Path | None = None) -> Path:
    """Додає до кореневого журналу файл JSON з щодобовою ротацією; повертає шлях до файлу."""
    path = Path(log_dir or os.environ.get("PAD_LOG_DIR", "logs")) / "frs-pad.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = TimedRotatingFileHandler(
        path, when="midnight", backupCount=KEEP_DAYS, encoding="utf-8"
    )
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.addHandler(handler)
    level, unknown = env_log_level()
    root.setLevel(level)
    warn_unknown_level(unknown)
    return path
