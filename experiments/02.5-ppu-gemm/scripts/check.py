"""Compare an interpolated 16-rank prediction with independent end-to-end data."""

import hashlib
import json
import sys
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def rebuild(exp, out):
    src = ROOT / "data/check16"
    expected = {f"data/repeat-16-{i:02}.jsonl" for i in range(16)} | {
        "pre-0.json",
        "pre-1.json",
    }
    for line in (src / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        if (
            name not in expected
            or sha != hashlib.sha256((src / name).read_bytes()).hexdigest()
        ):
            raise ValueError(name)
        expected.remove(name)
    if expected or not __debug__:
        raise ValueError("Incomplete or unchecked validation")
    estimate = run_path(str(ROOT / "scripts/predict.py"))["estimate"]
    prediction = estimate(256, 16, "all_reduce", exp)
    groups = {key: [] for key in ("compute", "reduce", "serial")}
    for rank in range(16):
        lines = (src / f"data/repeat-16-{rank:02}.jsonl").read_text().splitlines()
        for key, r in zip(groups, map(json.loads, lines), strict=True):
            assert (
                r["case"] == key
                and r["rank"] == rank
                and len(r["us"]) == 15
                and min(r["us"]) > 0
            )
            groups[key].append(r["us"])
    measured = {
        key: median(max(w) for w in zip(*values, strict=True))
        for key, values in groups.items()
    }
    errors = {
        key: 100 * (prediction[key] / measured["serial"] - 1)
        for key in ("serial_us", "calibrated_serial_us")
    }
    result = dict(prediction=prediction, measured_us=measured, error_pct=errors)
    (out / "check16.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    rebuild(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent, ROOT / "reports")
