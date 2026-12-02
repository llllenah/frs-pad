"""Видалення всіх даних учасника набору на його запит (відкликання згоди).

Видаляються:
    data/recordings/<псевдонім>_<тип>_<час>/   записи сеансів: відео і анотації (session.json.enc,
                                              annotation.json.enc, вкладені сеанси імпорту)
    data/features.csv                         рядки ознак, де subject = псевдонім
    data/enrolled/<псевдонім>.npy.enc, .npy   еталон учасника
Записи інших учасників, де псевдонім указано як цільове обличчя атаки, лише показуються:
це записи іншої особи, рішення про них дослідник приймає окремо.
Без --yes нічого не видаляється, скрипт лише показує, що буде видалено. Після видалення
в журнал аудиту (data/audit.jsonl) пишеться подія participant_forget.

Приклади:
    python scripts/forget_participant.py P05            # перелік без видалення
    python scripts/forget_participant.py P05 --yes      # видалити
    python scripts/forget_participant.py P05 --data D:/frs-data --yes
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pad.auth import Auth, UserStore  # noqa: E402
from pad.cli import setup_console  # noqa: E402
from pad.storage import SUFFIX  # noqa: E402

PSEUDONYM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")  # як у pad/server.py
TYPES = ("bona_fide", "attack")


def recording_dirs(recordings: Path, participant: str) -> list[Path]:
    """Теки записів учасника: <псевдонім>_<тип>_<РРРРММДД>_<ГГХХСС>[_n]."""
    pattern = re.compile(
        rf"^{re.escape(participant)}_(?:{'|'.join(TYPES)})_\d{{8}}_\d{{6}}(?:_\d+)?$"
    )
    if not recordings.is_dir():
        return []
    return sorted(p for p in recordings.iterdir() if p.is_dir() and pattern.match(p.name))


def enrolled_files(enrolled: Path, participant: str) -> list[Path]:
    """Файли еталона учасника (зашифрований і застарілий відкритий)."""
    files = [enrolled / f"{participant}.npy{SUFFIX}", enrolled / f"{participant}.npy"]
    return [f for f in files if f.is_file()]


def read_features(path: Path) -> tuple[list[str], list[dict]]:
    """Заголовок і рядки CSV ознак без перетворення значень (файл переписується як є)."""
    if not path.is_file():
        return [], []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def write_features(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Записує CSV через тимчасовий файл, щоб перерваний запис не пошкодив набір."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def forget(participant: str, data: Path, features: Path, apply: bool, log=print) -> dict:
    """Знаходить (і з apply=True видаляє) дані учасника; повертає підсумок для журналу аудиту."""
    dirs = recording_dirs(data / "recordings", participant)
    enrolled = enrolled_files(data / "enrolled", participant)
    fieldnames, rows = read_features(features)
    keep = [r for r in rows if r.get("subject") != participant]
    removed_rows = len(rows) - len(keep)
    as_target = sorted({r.get("session_uid", "") for r in keep if r.get("target") == participant})

    log(f"Учасник {participant}, тека даних {data}")
    log(f"  записи сеансів (відео і анотації): {len(dirs)}")
    for d in dirs:
        log(f"    {d.name}")
    log(f"  рядки ознак у {features.name}: {removed_rows}")
    log(f"  еталон: {', '.join(f.name for f in enrolled) or 'немає'}")
    if as_target:
        log(
            f"  увага: {participant} – цільове обличчя в записах інших учасників "
            "(не видаляються): " + ", ".join(as_target)
        )
    summary = {
        "recordings": [d.name for d in dirs],
        "features_rows": removed_rows,
        "enrolled": [f.name for f in enrolled],
    }
    if not apply:
        return summary
    for d in dirs:
        shutil.rmtree(d)
    if removed_rows:
        write_features(features, fieldnames, keep)
    for f in enrolled:
        f.unlink()
    return summary


def main(argv: list[str] | None = None) -> int:
    """Точка входу командного рядка."""
    setup_console()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("participant", help="псевдонім учасника, наприклад P05")
    ap.add_argument(
        "--data",
        default=os.environ.get("PAD_DATA_DIR", str(ROOT / "data")),
        help="тека з recordings/, enrolled/, features.csv і audit.jsonl",
    )
    ap.add_argument("--features", help="CSV ознак (типово <data>/features.csv)")
    ap.add_argument("--yes", action="store_true", help="справді видалити (без нього лише перелік)")
    args = ap.parse_args(argv)

    participant = args.participant.strip()
    if not PSEUDONYM_RE.match(participant):
        print(
            "псевдонім: лише латинські літери, цифри, «-» і «_», до 32 символів (наприклад, P05)",
            file=sys.stderr,
        )
        return 2
    data = Path(args.data)
    features = Path(args.features) if args.features else data / "features.csv"
    summary = forget(participant, data, features, apply=args.yes)
    if not (summary["recordings"] or summary["features_rows"] or summary["enrolled"]):
        print(f"даних учасника {participant} не знайдено, нічого не видалено")
        return 1
    if not args.yes:
        print("Нічого не видалено. Щоб видалити, повторіть команду з --yes.")
        return 0
    auth = Auth(UserStore(data / "users.json"), None, data / "audit.jsonl")  # лише журнал аудиту
    auth.audit(None, "participant_forget", participant, {**summary, "via": "cli"})
    print(f"Дані учасника {participant} видалено, подію записано в {data / 'audit.jsonl'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
