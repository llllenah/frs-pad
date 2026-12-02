"""Перевірка скрипта навчання на синтетичних даних."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_train_synthetic(tmp_path):
    out = tmp_path / "run"
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train.py"), "--synthetic", "--out", str(out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    assert res.returncode == 0, res.stderr
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["split"] == "leave-one-subject-out"
    for name in ("threshold", "logistic"):
        s = metrics["metrics"][name]["session"]
        assert 0.0 <= s["eer"] <= 1.0 and 0.0 <= s["auc"] <= 1.0
        assert {"apcer", "bpcer", "acer"} <= set(s["operating_point"])
        assert "bpcer20" in s
    for f in ("det.png", "roc.png", "folds.csv", "session_scores.csv", "model_logistic.json"):
        assert (out / f).exists(), f


def _record(tmp_path, name, decision, attempts):
    """session.json з рівним рядом подібності; attempts – списки прапорців «виконано»."""
    import json

    t = [round(i / 30, 4) for i in range(30 * 40)]
    out, t0 = [], 2.0
    for flags in attempts:
        chs = []
        for ok in flags:
            chs.append(
                {"challenge_type": "cover_left", "performed": ok, "t_start": t0, "t_end": t0 + 3.0}
            )
            t0 += 6.0
        out.append(chs)
    rec = {
        "metadata": {"participant": "P01", "presentation_type": "bona_fide"},
        "settings": {},
        "decision": {
            "decision": decision,
            "explanation": {
                "t0": 0.0,
                "attempts": out,
                "series": {"t": t, "s_ref": [0.9] * len(t), "s_enr": [0.8] * len(t)},
            },
        },
    }
    folder = tmp_path / name
    folder.mkdir()
    (folder / "session.json").write_text(json.dumps(rec), encoding="utf-8")
    return folder / "session.json"


def test_decided_marks_only_the_attempt_that_gives_a_live_decision(tmp_path):
    """Оцінку живого сеансу формує лише остання спроба з усіма виконаними викликами."""
    from pad.dataset import rows_from_recording

    def decided(name, decision, attempts):
        return [
            (r["attempt"], r["decided"])
            for r in rows_from_recording(_record(tmp_path, name, decision, attempts))
        ]

    assert decided("a", "bona_fide", [[True, False], [True, True]]) == [(1, 0), (2, 1), (2, 1)]
    assert decided("b", "failed", [[True, False], [True, False]]) == [(1, 0), (2, 0)]
    assert decided("c", "offline", [[True, True, False]]) == [
        (1, 0),
        (1, 0),
    ]  # офлайн-запис без повторів
    assert decided("d", "offline", [[True, True, True]]) == [(1, 1)] * 3


def test_live_session_rule_scores_only_decided_challenges(tmp_path):
    import numpy as np

    sys.path.insert(0, str(ROOT / "scripts"))
    import train

    data = {"decided": np.array([1, 0, 1, 0])}
    idx = np.arange(4)
    try:
        train.SESSION_RULE = "live"
        assert train.scored(data, idx).tolist() == [0, 2]
        train.SESSION_RULE = "all_performed"
        assert train.scored(data, idx).tolist() == [0, 1, 2, 3]
    finally:
        train.SESSION_RULE = "all_performed"
