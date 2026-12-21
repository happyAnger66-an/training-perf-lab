"""Estimate extra, non-overlapped host time tolerable for a 1.03x wall-clock speedup."""
import csv
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
LESSONS = (303, 305, 307, 309)


def limit(serial_us, dual_us):
    """Exclusive bound per eight-step group, charged only to the dual stream path."""
    return 8 * (serial_us / 1.03 - dual_us)


def collect(lesson):
    path, = (ROOT / "experiments").glob(f"02.{lesson}-*")
    cfg = run_path(str(path / "scripts/analyze.py"))
    modes = {cfg["AUX"][i]: c for i, c in enumerate(cfg["CASES"]) if cfg["DEPTH"][i] == 2}
    assert set(modes) == {0, 1}
    banks = set(cfg["BANKS"])
    assert len(banks) == 1
    with (path / "reports/runs.csv").open() as f:
        timed = {(x["tag"], x["case"]): float(x["us"]) for x in csv.DictReader(f)
                 if x["clock"] == "wall"}
    samples = {}
    for f in sorted(path.glob("data/*/run-*.jsonl")):
        for row in map(json.loads, f.read_text().splitlines()):
            if row["case"] not in modes.values():
                continue
            key = row["seed"], row["case"], row["round"]
            assert key not in samples and row["batch"] == 768
            assert len(row["wall"]) == 3 and min(row["wall"]) > 0
            samples[key] = median(row["wall"])
    assert len(samples) == 40
    for s in cfg["SEEDS"]:
        serial, dual = ([samples[s, modes[j], i] for i in range(1, 6)] for j in (0, 1))
        a, b = median(serial), median(dual)
        for j, v in enumerate((a, b)):
            assert math.isclose(v, timed[str(s), modes[j]], rel_tol=1e-9)
        yield dict(lesson=lesson, seed=s+cfg["SEED_OFFSET"], banks=next(iter(banks)),
                   source="pinned" if cfg["HOST_PINNED"] else "pageable",
                   serial_us=a, dual_us=b, fast_serial_us=min(serial), slow_dual_us=max(dual),
                   tie_us=8*(a-b), limit_us=limit(a, b), envelope_us=limit(min(serial), max(dual)))


def write(out):
    rows = [r for n in LESSONS for r in collect(n)]
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    with (ROOT / "reports/loader-budget-20261220.csv").open("w") as out:
        write(out)
