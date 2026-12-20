"""Verify startup time, the common trajectory and paired controls before aggregation."""
import csv
import io
import json
from pathlib import Path
from runpy import run_path
import unittest

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT/"scripts/first_20261220.py"))


class FirstControls(unittest.TestCase):
    def test_aggregate(self):
        # Rebuild directly measured totals without adding the two component medians.
        for name,rows in M["generate"]():
            out=io.StringIO()
            M["WRITE"](out,rows)
            self.assertEqual(out.getvalue(),(ROOT/"reports"/f"first-{name}-20261220.csv").read_text())

    def test_pairs(self):
        # Each decision needs four paired seeds and a strict 3% threshold.
        for n in M["LESSONS"]:
            positions={}
            for merged,pairs in M["collect"](n):
                self.assertEqual(len({v["seed"] for v in pairs}),4)
                self.assertEqual(merged["first_pass"],int(all(v["paired_drop"]>.03 for v in pairs)))
                for v in pairs:
                    self.assertAlmostEqual(v["setup_ms"]+v["window_ms"],v["total_ms"])
                    positions.setdefault(v["seed"],[]).append(v["position"])
            for order in positions.values():
                self.assertEqual(sorted(order),[1,2,3])

    def test_history(self):
        # Preflight versus direct first training must preserve matching trajectories.
        ref={}
        for n in [277,279,*M["LESSONS"]]:
            p,=(ROOT/"experiments").glob(f"02.{n}-*")
            cfg=run_path(str(p/"scripts/analyze.py"))
            for f in p.glob("data/*/run-*.jsonl"):
                for row in map(json.loads,f.read_text().splitlines()):
                    if row["round"]!=1:
                        continue
                    j=cfg["CASES"].index(row["case"])
                    key=cfg["SEED_OFFSET"]+row["seed"],cfg["BANKS"][j],cfg["CUTOFF"][j]
                    self.assertEqual(ref.setdefault(key,row["checks"]),row["checks"],key)

    def test_figure(self):
        # The figure reads the exact CSVs used to assess all paired decisions.
        plot=run_path(str(ROOT/"scripts/plot_first_20261220.py"))["plot"]
        self.assertEqual(plot(),(ROOT/"reports/first-20261220.svg").read_text())

    def test_swapped_positions(self):
        # Only the order of direct and one-copy trials changes in the repeats.
        for repeat,original in {295:291,297:293}.items():
            def positions(lesson):
                return {(v["case"],v["seed"]):v["position"] for _,pairs in M["collect"](lesson) for v in pairs}
            a,b=positions(original),positions(repeat)
            for (case,seed),slot in a.items():
                self.assertEqual(slot,b[f"t540_{2-int(case[-1])}",seed])
