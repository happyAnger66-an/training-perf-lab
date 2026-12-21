"""Verify startup time, the common trajectory and paired controls before aggregation."""
import csv
import io
import json
from pathlib import Path
from runpy import run_path
import unittest

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT/"scripts/dual_20261220.py"))


class DualControls(unittest.TestCase):
    def test_aggregate(self):
        # Rebuild directly measured totals without adding the two component medians.
        for name,rows in M["generate"]():
            out=io.StringIO()
            M["WRITE"](out,rows)
            self.assertEqual(out.getvalue(),(ROOT/"reports"/f"dual-{name}-20261220.csv").read_text())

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
                self.assertEqual(sorted(order),list(range(1,len(order)+1)))

    def test_history(self):
        # Preflight versus direct first training must preserve matching trajectories.
        ref={}
        for n in [283,285,*M["LESSONS"]]:
            p,=(ROOT/"experiments").glob(f"02.{n}-*")
            cfg=run_path(str(p/"scripts/analyze.py"))
            for f in p.glob("data/*/run-*.jsonl"):
                for row in map(json.loads,f.read_text().splitlines()):
                    if row["round"]!=1:
                        continue
                    j=cfg["CASES"].index(row["case"])
                    key=cfg["SEED_OFFSET"]+row["seed"],cfg["BANKS"][j],cfg["CUTOFF"][j]
                    self.assertEqual(ref.setdefault(key,row["checks"]),row["checks"],key)


    def test_overlap(self):
        # Intersect aligned compute and transfer intervals, never count a hidden copy twice.
        for n in M["LESSONS"]:
            for r,_ in M["collect"](n):
                if r["max_bias"]>.05:
                    self.assertEqual(r["overlap_us"],"")
                    continue
                self.assertAlmostEqual(r["copy_us"],r["overlap_us"]+r["exposed_us"])
                self.assertGreaterEqual(r["exposed_us"],-1e-4)
                self.assertGreaterEqual(r["gap_us"],-1e-4)
                if r["source"]=="resident":
                    self.assertEqual(r["bytes_per_window"],0)
                else:
                    self.assertEqual(r["bytes_per_window"],96*4320*768*2)
                if not r["aux"] or r["depth"]==1:
                    self.assertLess(abs(r["overlap_us"]),1e-4)
                if r["depth"]:
                    self.assertGreater(r["copy_us"],0)


    def test_interval_union(self):
        # Independently merge the entire trace without relying on step boundaries.
        for n in M["LESSONS"]:
            path,=(ROOT/"experiments").glob(f"02.{n+1}-*")
            with (path/"reports"/"summary.csv").open() as f:
                stats={(r["case"],r["tag"]):r for r in csv.DictReader(f)}
            for folder,tag in [("measure","a"),("replicate","b")]:
                for row in map(json.loads,(path/"data"/folder/"events.jsonl").read_text().splitlines()):
                    s=stats[row["case"],tag]
                    intervals=sorted((t,t+d) for _,t,d in row["events"])
                    start=stop=intervals[0][0]
                    union=0.
                    for a,b in intervals:
                        union+=max(0.,b-max(a,stop))
                        stop=max(stop,b)
                    overlap=sum(d for _,_,d in row["events"])-union
                    self.assertAlmostEqual(overlap/768,float(s["overlap_us"]),places=5)
                    self.assertAlmostEqual((stop-start-union)/768,float(s["gap_us"]),places=5)

    def test_sources(self):
        for n in M["LESSONS"]:
            path,=(ROOT/"experiments").glob(f"02.{n}-*")
            expected={r["case"]:r for r,_ in M["collect"](n)}
            for f in path.glob("data/*/run-*.jsonl"):
                for x in map(json.loads,f.read_text().splitlines()):
                    if x["round"]!=1:
                        continue
                    p=x["probe"]
                    r=expected[x["case"]]
                    self.assertEqual(p.get("host_pinned",0),int(r["source"]=="H2D-pinned"))
                    self.assertEqual(p.get("host_groups",0),r["banks"] if r["source"].startswith("H2D") else 0)
                    self.assertEqual(p["stage_bytes"],r["stage_bytes"])

    def test_plot(self):
        # Rebuild the four tracks from independently verified, aligned trace intervals.
        plot=run_path(str(ROOT/"scripts/plot_dual_20261220.py"))["plot"]
        self.assertEqual(plot(),(ROOT/"reports/dual-20261220.svg").read_text())
