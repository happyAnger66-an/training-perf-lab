"""Model one fixed-weight local BF16 projection followed by one collective."""

import argparse
import csv
import json
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[1]


def estimate(m, world, op, experiments=ROOT.parent):
    old = experiments / "02.4-ppu-m890p"
    model = json.loads((old / "reports/model.json").read_text())
    with (ROOT / "reports/profile.csv").open() as f:
        model["single"]["fixed_weight_us"] = {
            r["m"] + "x4096x4096": float(r["ppu_us"]) for r in csv.DictReader(f)
        }
    with (ROOT / "reports/comm.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["op"] == op]
    if world not in (8, 16, 32) or not rows:
        raise ValueError("Unknown collective or rank count")
    model["payload_MiB"] = [float(r["mib"]) for r in rows]
    model["collective_us"] = {str(world): {op: [float(r[f"us{world}"]) for r in rows]}}
    return run_path(str(old / "scripts/predict.py"))["estimate"](
        model, m, 4096, 4096, op, world
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--world", type=int, choices=[8, 16, 32], default=16)
    parser.add_argument(
        "--op",
        choices=["all_reduce", "reduce_scatter", "all_to_all", "all_gather"],
        default="all_reduce",
    )
    print(json.dumps(estimate(**vars(parser.parse_args())), indent=2))
