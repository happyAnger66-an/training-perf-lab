"""Rebuild PPU tables from raw samples with only the Python standard library."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
NODES = range(4)
SIZES = (4096, 8192, 16384)
OPS = ("all_reduce", "all_gather", "all_to_all")
PAYLOADS = (0.0625, 1, 4, 16, 64, 256)
SHAPES = (64, 256, 1024, 4096)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify():
    names = set()
    for line in (DATA / "manifests.sha256").read_text().splitlines():
        digest, name = line.split()
        if (
            Path(name).name != name
            or hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"Invalid checksum for {name}")
        names.add(name)
    expected = {
        f"{op}-{i}.jsonl" for op in ("single", "steady", "sensors") for i in NODES
    }
    expected.update(f"inventory-{i}.json" for i in NODES)
    expected.update(f"rank-{w}-{i:02}.jsonl" for w in (8, 32) for i in range(w))
    expected.update(f"check-{w}-{i:02}.jsonl" for w in (8, 32) for i in range(w))
    expected.update(f"repeat-{w}-{i:02}.jsonl" for w in (8, 32) for i in range(w))
    if names != expected:
        raise ValueError(names ^ expected)
    for i in NODES:
        info = json.loads((DATA / f"inventory-{i}.json").read_text())
        assert len(info["cards"]) == info["count"] == 8
        assert all(
            c["name"] == "ZW-M890P" and float(c["memory.used"]) <= 1024
            for c in info["cards"]
        )


def save(out, name, rows):
    with (out / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )


def work(case, size):
    if case == "copy":
        return 2 * size * 2**20
    return 2 * size * (8192 if case == "compute" else 4096) ** 2


def intensity(m):
    return work("reuse", m) / (2 * (2 * m * 4096 + 4096**2))


def singles(path):
    rows = read(path)
    keys = [("copy", s) for s in (128, 512, 1024)] + [("compute", 8192)]
    keys += [(op, m) for m in SHAPES for op in ("reuse", "rotate")]
    assert len(rows) == 60
    result = {}
    for case, size in keys:
        group = [r for r in rows if (r["case"], r["size"]) == (case, size)]
        assert sorted(r["iteration"] for r in group) == [1, 2, 3, 4, 5]
        for r in group:
            ms = r["samples_ms"]
            assert len(ms) == 100 and all(math.isfinite(x) and x > 0 for x in ms)
            assert math.isclose(work(case, size) / median(ms) / 1e9, r["rate"])
        result[case, size] = median(r["rate"] for r in group)
    return result


def roofline(experiments, out):
    h = singles(experiments / "02-roofline/data/worker-roofline.jsonl")
    cards = [singles(DATA / f"single-{i}.jsonl") for i in NODES]
    p = {k: median(c[k] for c in cards) for k in h}
    bw = p["copy", 1024]
    peak = p["compute", 8192]
    rows = []
    for k, v in p.items():
        case, m = k
        ai = intensity(m) if case in ("reuse", "rotate") else None
        model = min(peak, bw * ai) if ai else None
        rows.append(
            dict(
                case=case,
                size=m,
                unit="TB/s" if case == "copy" else "TFLOP/s",
                **{f"node{i}": cards[i][k] for i in NODES},
                ppu=v,
                h200=h[k],
                ratio=v / h[k],
                flop_per_byte=ai,
                model=model,
                model_fraction=v / model if model else None,
                ppu_us=work(case, m) / v / 1e6,
            )
        )
    save(out, "single", rows)
    return dict(
        fixed_weight_us={
            f"{m}x4096x4096": work("reuse", m) / p["reuse", m] / 1e6 for m in SHAPES
        },
        copy_TBps=bw,
        bf16_TFLOPs=peak,
        ridge_FLOP_per_B=peak / bw,
        ridge_M=peak / bw / (1 - 2 * peak / bw / 4096),
    )


def sustained(experiments, out):
    with (
        experiments / "02.1-gpu-sustained-performance/reports/summary.csv"
    ).open() as f:
        h = list(csv.DictReader(f))
    rows = []
    for i in NODES:
        data = read(DATA / f"steady-{i}.jsonl")
        sensors = read(DATA / f"sensors-{i}.jsonl")
        for n in SIZES:
            windows = [w for w in data if w[0] == n]
            t0 = windows[0][1]
            assert 120 <= windows[-1][2] - t0 < 122
            stable = [w for w in windows if 10 <= (w[1] + w[2]) / 2 - t0 < 120]
            assert all(w[3] == 512 // (n // 4096) ** 3 and w[4] > 0 for w in stable)
            total = sum(w[3] for w in stable) * 2 * n**3
            rate = total / sum(w[4] for w in stable) / 1e9
            wall = total / (stable[-1][2] - stable[0][1]) / 1e12
            samples = [r for r in sensors if 10 <= r[0] - t0 < 120]
            assert len(samples) > 190 and stable[-1][2] - stable[0][1] > 109
            watts, temp, util, clock, mem = map(mean, list(zip(*samples))[1:])
            ref = median(float(r["steady"]) for r in h if int(r["n"]) == n)
            rows.append(
                dict(
                    node=i,
                    n=n,
                    windows=len(stable),
                    samples=len(samples),
                    TFLOPs=rate,
                    wall_TFLOPs=wall,
                    watts=watts,
                    temp_C=temp,
                    util_pct=util,
                    core_MHz=clock,
                    mem_MHz=mem,
                    h200_TFLOPs=ref,
                    ratio=rate / ref,
                )
            )
    save(out, "steady", rows)
    return {str(n): median(r["TFLOPs"] for r in rows if r["n"] == n) for n in SIZES}


def slowest_windows(samples):
    return [max(window) for window in zip(*samples, strict=True)]


def collective(out):
    table = []
    screen = []
    for world in (8, 32):
        data = {}
        for rank in range(world):
            rows = read(DATA / f"rank-{world}-{rank:02}.jsonl")
            assert len(rows) == (18 if world == 8 else 20)
            for r in rows:
                assert r["rank"] == rank and all(
                    math.isfinite(v) and v > 0 for v in r["us"]
                )
                op = r["case"]
                if op in ("gemm", "copy"):
                    assert world == 32 and len(r["us"]) == 7
                    assert r["work"] == (2 * 4096**3 if op == "gemm" else 2**30)
                    rate = r["work"] / median(r["us"]) / 1e6
                    screen.append(
                        dict(
                            rank=rank,
                            node=rank // 8,
                            card=rank % 8,
                            case=op,
                            unit="TB/s" if op == "copy" else "TFLOP/s",
                            rate=rate,
                        )
                    )
                else:
                    assert len(r["us"]) == 15 and r["batch"] == (
                        16 if r["mib"] <= 4 else 4
                    )
                    data[op, r["mib"], rank] = r["us"]
        for op in OPS:
            for mib in PAYLOADS:
                times = slowest_windows([data[op, mib, r] for r in range(world)])
                us = median(times)
                table.append(
                    dict(
                        world=world,
                        case=op,
                        MiB=mib,
                        median_us=us,
                        min_us=min(times),
                        max_us=max(times),
                        payload_GBps=mib * 2**20 / us / 1e3,
                        **{f"window{i}_us": v for i, v in enumerate(times)},
                    )
                )
    assert len(set((r["rank"], r["case"]) for r in screen)) == 64
    save(out, "screen", screen)
    save(out, "collective", table)
    return {
        str(w): {
            op: [r["median_us"] for r in table if r["case"] == op and r["world"] == w]
            for op in OPS
        }
        for w in (8, 32)
    }


def validation(model, out):
    from predict import estimate

    rows = []
    for trial, w in (("check", 8), ("check", 32), ("repeat", 8), ("repeat", 32)):
        groups = {key: [] for key in ("compute", "reduce", "serial")}
        for rank in range(w):
            data = read(DATA / f"{trial}-{w}-{rank:02}.jsonl")
            assert [r["case"] for r in data] == list(groups)
            for r in data:
                assert r["rank"] == rank and len(r["us"]) == 15
                assert all(math.isfinite(t) and t > 0 for t in r["us"])
                groups[r["case"]].append(r["us"])
        measured = {
            key: median(slowest_windows(group)) for key, group in groups.items()
        }
        base = estimate(model, 256, 4096, 4096, "all_reduce", w)
        corrected = base["calibrated_serial_us"]
        rows.append(
            dict(
                trial=trial,
                world=w,
                gemm_us=measured["compute"],
                reduce_us=measured["reduce"],
                serial_us=measured["serial"],
                predicted_gemm_us=base["roofline_us"],
                predicted_reduce_us=base["communication_us"],
                predicted_serial_us=base["serial_us"],
                error_pct=100 * (base["serial_us"] / measured["serial"] - 1),
                calibrated_us=corrected,
                calibrated_error_pct=100 * (corrected / measured["serial"] - 1),
            )
        )
    save(out, "validation", rows)


def analyze(experiments, out):
    if not __debug__:
        raise RuntimeError("Enable assertions for archive validation")
    verify()
    out.mkdir(exist_ok=True)
    model = {
        "device": "ZW-M890P",
        "dtype": "BF16",
        "single": roofline(experiments, out),
        "steady_TFLOPs": sustained(experiments, out),
        "payload_MiB": PAYLOADS,
        "collective_us": collective(out),
    }
    validation(model, out)
    (out / "model.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    analyze(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent, ROOT / "reports")
