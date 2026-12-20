"""Validate measured service times. Replay a single consumer with exogenous releases."""
import json
from itertools import groupby
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DW = run_path(str(ROOT.parent / "02.18-ppu-dw/scripts/analyze.py"))
BASE, SEEDS, SHAPES = (DW[k] for k in ("BASE", "SEEDS", "SHAPES"))
PLANS = ("1111", "112", "121", "211", "13", "31", "22", "4")
BUILDS = {"a": SEEDS[:2], "b": SEEDS[2:]}
GAPS = range(0, 1001, 5)


def finish(plan, services, arrivals):
    """Each group waits for its last member before the first copy."""
    if (plan not in PLANS or len(plan) != len(services) or len(arrivals) != 4
            or any(x <= 0 or not isfinite(x) for x in services)
            or any(x < 0 or not isfinite(x) for x in arrivals)
            or list(arrivals) != sorted(arrivals)):
        raise ValueError("invalid partition, service or arrival time")
    done, count = 0., 0
    for group, cost in zip(plan, services):
        count += int(group)
        done = max(done, arrivals[count-1]) + cost
    return done


def aggregate(vectors):
    return tuple(map(median, zip(*vectors, strict=True)))


def parse(path, seeds):
    BASE["verify_device"](path, seeds)
    samples = {}
    for seed in seeds:
        for line in (path / f"run-{seed}.jsonl").read_text().splitlines():
            x = json.loads(line)
            sh = x["t"], x["h"], x["o"]
            p = x["plan"]
            key = seed, sh, p, x["round"]
            assert key not in samples and x["seed"] == seed and sh in SHAPES and p in PLANS
            assert x["checked"] == sh[1]*sh[2] and x["cpu"] == 257 and x["batch"] == 1
            whole, groups = x["us"], x["stages_us"]
            assert len(whole) == len(groups) == 7 and all(len(g) == len(p) for g in groups)
            assert all(isfinite(v) and v > 0 for g in [whole, *groups] for v in g)
            samples[key] = (median(whole), *aggregate(groups))
    keys = {(s, sh, p) for s in seeds for sh in SHAPES for p in PLANS}
    assert set(samples) == {(*k, r) for k in keys for r in range(1, 6)}
    return {k: aggregate([samples[(*k, r)] for r in range(1, 6)]) for k in keys}


def costs(data):
    a, b = data / "measure", data / "replicate"
    runs = parse(a, BUILDS["a"]) | parse(b, BUILDS["b"])
    for name in ("sdk.txt", "resources.csv", "compiler.txt"):
        assert (a/name).read_bytes() == (b/name).read_bytes()
    for tag, members in [*BUILDS.items(), ("both", BUILDS)]:
        for sh in SHAPES:
            for p in PLANS:
                runs[tag, sh, p] = aggregate([runs[s, sh, p] for s in members])
    return runs


def analyze(data, dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs = costs(data)
    stages, selected, intervals = [], [], []
    for t, h, o in SHAPES:
        sh = (t, h, o)
        shape = dict(t=t, h=h, o=o)
        valid = dict.fromkeys(PLANS, True)
        for tag in (*SEEDS, *BUILDS, "both"):
            for p in PLANS:
                whole, *svc = runs[tag, sh, p]
                bias = sum(svc)/whole - 1
                if tag in BUILDS and abs(bias) > .05:
                    valid[p] = False
                stages.append(dict(**shape, tag=tag, plan=p, direct_us=whole,
                                   marked_us=sum(svc), bias_pct=bias*100,
                                   **{f"stage{i}_us": v for i, v in enumerate(svc, 1)}))
        def predict(tag, p, g):
            return finish(p, runs[tag, sh, p][1:], [0, g, 2*g, 3*g])

        def gate(p, gap):
            if not valid["1111"] or not valid[p]:
                return "biased"
            def ratios(tags):
                return [predict(tag, "1111", gap)/predict(tag, p, gap) for tag in tags]
            return BASE["gate"](ratios(BUILDS), ratios(SEEDS))

        scan = []
        for g in GAPS:
            times = {p: predict("both", p, g) for p in PLANS}
            best = min(PLANS, key=times.get)
            scan.append((g, best, gate("4", g), gate(best, g)))
            if g in (0, 200, 500, 1000):
                selected.append(dict(**shape, gap_us=g, fit_plan=best,
                                     beta_us=times["1111"], pack2_us=times["22"],
                                     pack4_us=times["4"], pack4_tail_us=times["4"]-3*g,
                                     beta_tail_us=times["1111"]-3*g,
                                     fit_us=times[best], pack4_ratio=times["1111"]/times["4"],
                                     fit_ratio=times["1111"]/times[best],
                                     pack4_gate=gate("4",g), fit_gate=gate(best,g)))
        for (best, gate4, gate_best), items in groupby(scan, lambda x: x[1:]):
            gaps = [row[0] for row in items]
            intervals.append(dict(**shape, from_us=gaps[0], to_us=gaps[-1],
                                  fit_plan=best, pack4_gate=gate4, fit_gate=gate_best))
    for name, rows in (("stages", stages), ("model", selected), ("ranges", intervals)):
        BASE["write"](dest/(name+".csv"), rows)


if __name__ == "__main__":
    analyze(ROOT/"data", ROOT/"reports")
