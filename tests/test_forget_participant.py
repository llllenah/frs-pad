"""Видалення даних учасника на його запит (scripts/forget_participant.py) у тимчасовій теці."""

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "forget_participant.py"
COLUMNS = [
    "subject",
    "session_uid",
    "label",
    "pai_species",
    "target",
    "challenge_type",
    "s_ref_before_min",
]


def make_data(root: Path) -> Path:
    """Тека даних з записами P05 і P06, рядками ознак і еталонами."""
    data = root / "data"
    for name in (
        "P05_bona_fide_20261101_100000",
        "P05_attack_20261101_100500_2",
        "P06_bona_fide_20261101_101000",
        "P05x_bona_fide_20261101_102000",
    ):
        folder = data / "recordings" / name
        (folder / f"{name}_s01").mkdir(parents=True)
        (folder / "video.mp4.enc").write_bytes(b"x")
        (folder / "session.json.enc").write_bytes(b"x")
        (folder / f"{name}_s01" / "session.json.enc").write_bytes(b"x")
    (data / "enrolled").mkdir(parents=True)
    for name in ("P05.npy.enc", "P05.npy", "P06.npy.enc"):
        (data / "enrolled" / name).write_bytes(b"x")
    rows = [
        {
            "subject": "P05",
            "session_uid": "P05_bona_fide_20261101_100000",
            "label": 0,
            "challenge_type": "cover_left",
        },
        {
            "subject": "P05",
            "session_uid": "P05_attack_20261101_100500_2",
            "label": 1,
            "pai_species": "deep_live_cam",
            "target": "T01",
            "challenge_type": "turn_head",
        },
        {
            "subject": "P06",
            "session_uid": "P06_attack_20261101_103000",
            "label": 1,
            "pai_species": "deep_live_cam",
            "target": "P05",
            "challenge_type": "cover_mouth",
        },
        {
            "subject": "P06",
            "session_uid": "P06_bona_fide_20261101_101000",
            "label": 0,
            "challenge_type": "cover_left",
        },
    ]
    with open(data / "features.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({"s_ref_before_min": "0.91", **r})
    return data


def run(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )


def snapshot(data: Path) -> list[str]:
    return sorted(str(p.relative_to(data)) for p in data.rglob("*"))


def test_dry_run_deletes_nothing(tmp_path):
    data = make_data(tmp_path)
    before, csv_before = snapshot(data), (data / "features.csv").read_bytes()
    res = run("P05", "--data", str(data))
    assert res.returncode == 0, res.stderr
    assert (
        "записи сеансів (відео і анотації): 2" in res.stdout
        and "рядки ознак у features.csv: 2" in res.stdout
    )
    assert "P05.npy.enc" in res.stdout and "--yes" in res.stdout
    assert "цільове обличчя" in res.stdout and "P06_attack_20261101_103000" in res.stdout
    assert snapshot(data) == before and (data / "features.csv").read_bytes() == csv_before
    assert not (data / "audit.jsonl").exists()


def test_forget_with_yes_removes_only_this_participant(tmp_path):
    data = make_data(tmp_path)
    res = run("P05", "--data", str(data), "--yes")
    assert res.returncode == 0, res.stderr
    left = sorted(p.name for p in (data / "recordings").iterdir())
    assert left == ["P05x_bona_fide_20261101_102000", "P06_bona_fide_20261101_101000"]
    assert sorted(p.name for p in (data / "enrolled").iterdir()) == ["P06.npy.enc"]
    with open(data / "features.csv", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    assert reader.fieldnames == COLUMNS
    assert [r["subject"] for r in rows] == ["P06", "P06"] and rows[0]["target"] == "P05"
    assert rows[0]["s_ref_before_min"] == "0.91"
    entry = json.loads((data / "audit.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert entry["action"] == "participant_forget" and entry["target"] == "P05"
    assert entry["changes"]["features_rows"] == 2 and len(entry["changes"]["recordings"]) == 2
    assert (
        entry["changes"]["enrolled"] == ["P05.npy.enc", "P05.npy"]
        and entry["changes"]["via"] == "cli"
    )
    # повторний запуск: даних уже немає
    again = run("P05", "--data", str(data), "--yes")
    assert again.returncode == 1 and "не знайдено" in again.stdout
    assert len((data / "audit.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_bad_pseudonym_is_rejected(tmp_path):
    data = make_data(tmp_path)
    for bad in ("../P05", "P 05", "*"):
        res = run(bad, "--data", str(data), "--yes")
        assert res.returncode == 2
    assert (data / "recordings" / "P05_bona_fide_20261101_100000").exists()
