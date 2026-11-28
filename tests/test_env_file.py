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
