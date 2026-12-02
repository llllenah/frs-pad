"""Запуск сервера (scripts/serve.py): без TLS лише локальна адреса.

Виняток – явний прапорець --allow-insecure-lan.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "serve.py"


def load_serve():
    spec = importlib.util.spec_from_file_location("serve_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_insecure_lan_rule():
    serve = load_serve()
    assert serve.insecure_lan_error("127.0.0.1", tls=False, allow_insecure=False) is None
    assert serve.insecure_lan_error("localhost", tls=False, allow_insecure=False) is None
    assert serve.insecure_lan_error("0.0.0.0", tls=True, allow_insecure=False) is None
    assert serve.insecure_lan_error("0.0.0.0", tls=False, allow_insecure=True) is None
    message = serve.insecure_lan_error("192.168.1.5", tls=False, allow_insecure=False)
    assert "192.168.1.5" in message and "TLS" in message and "--allow-insecure-lan" in message


def test_default_host_stays_local():
    text = SCRIPT.read_text(encoding="utf-8")
    assert 'os.environ.get("PAD_HOST", "127.0.0.1")' in text


def test_lan_without_tls_refuses_to_start():
    """Сервер на 0.0.0.0 без сертифіката не запускається: код 2, моделі не завантажуються."""
    env = {
        **os.environ,
        "PAD_ALLOW_INSECURE_LAN": "0",
        "PAD_SSL_CERTFILE": "",
        "PAD_SSL_KEYFILE": "",
    }
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--host",
            "0.0.0.0",
            "--port",
            "8765",
            "--ssl-certfile",
            "",
            "--ssl-keyfile",
            "",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        env=env,
    )
    assert res.returncode == 2
    assert "сервер не запущено" in res.stderr and "--allow-insecure-lan" in res.stderr
