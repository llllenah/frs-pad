"""Читання файлу .env під час запуску сервера."""

from pad.cli import load_env_file


def test_load_env_file_sets_missing_and_keeps_existing(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "# коментар\n\nGOOGLE_CLIENT_ID=abc.apps.googleusercontent.com\n"
        'GOOGLE_CLIENT_SECRET="s3cr=t"\nPAD_JWT_SECRET=from-file\nEMPTY=\nbroken line\n',
        encoding="utf-8",
    )
    for name in ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "EMPTY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PAD_JWT_SECRET", "from-shell")

    loaded = load_env_file(env)

    import os

    assert sorted(loaded) == ["GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"]
    assert os.environ["GOOGLE_CLIENT_SECRET"] == "s3cr=t"
    assert os.environ["PAD_JWT_SECRET"] == "from-shell"
    assert "EMPTY" not in os.environ


def test_load_env_file_missing_file(tmp_path):
    assert load_env_file(tmp_path / "нема.env") == []


def test_env_example_dataset_key_hint_gives_valid_key(monkeypatch):
    """Підказка в .env.example дає ключ, який приймає pad/storage.py (32 байти в base64)."""
    import re
    import subprocess
    import sys
    from pathlib import Path

    from pad.storage import KEY_SIZE, load_key

    text = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    assert "token_hex" not in text and "44 символи base64" in text
    command = re.search(r'python -c "(import base64,secrets;[^"]+)"', text).group(1)
    key = subprocess.run(
        [sys.executable, "-c", command], capture_output=True, text=True
    ).stdout.strip()
    assert len(key) == 44
    monkeypatch.setenv("PAD_DATASET_KEY", key)
    assert len(load_key()) == KEY_SIZE
