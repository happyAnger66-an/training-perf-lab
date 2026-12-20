"""Verify resident inputs, training replay controls, and paired loss summaries."""
import csv
import io
import json
from pathlib import Path
from runpy import run_path
import unittest

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT/"scripts/banks_20261220.py"))


class BankControls(unittest.TestCase):
    def test_tables(self):
        # Recompute both CSVs and check the fixed-shape and timing conditions.
        items=[pair for n in M["LESSONS"] for pair in M["collect"](n)]
        for key,rows in (("endpoints",[r for r,_ in items]),("curves",[r for _,v in items for r in v])):
            out=io.StringIO()
            M["write"](out,rows)
            self.assertEqual(out.getvalue(),(ROOT/"reports"/f"banks-{key}-20261220.csv").read_text())
        for end,curve in items:
            self.assertEqual(end["passes"]*end["distinct_rows"],414720)
            self.assertEqual(end["input_bytes"],4320*2*(512*end["x_count"]+256*end["y_count"]))
            self.assertEqual(end["trace_timing_ok"],int(end["span_us"]!=""))
            self.assertEqual(end["quality_pass"],int(end["paired_drop_min"]>.03))
            self.assertEqual(len(curve),10)
            self.assertEqual(curve[-1]["unique_rows"],end["distinct_rows"])
            self.assertEqual(curve[-1]["step"],768)

    def test_checkpoints(self):
        # Equal teachers, prefixes and schedules must have equal checkpoint diagnostics.
        known={}
        repeats=0
        for n in M["LESSONS"]:
            p,=(ROOT/"experiments").glob(f"02.{n}-*")
            cfg=run_path(str(p/"scripts/analyze.py"))
            for f in p.glob("data/*/run-*.jsonl"):
                for x in map(json.loads,f.read_text().splitlines()):
                    if x["round"]!=1:
                        continue
                    j=cfg["CASES"].index(x["case"])
                    for v in x["checks"]:
                        step=v["i"]
                        key=(cfg["SEED_OFFSET"]+x["seed"],step,
                             min(step,8*cfg["BANKS"][j]),min(step,cfg["CUTOFF"][j]))
                        if key in known:
                            repeats+=1
                        self.assertEqual(known.setdefault(key,v),v,key)
        self.assertGreater(repeats,100)

    def test_copy_counts(self):
        # Every staging operation is outside the graph and covers an entire group.
        for n in M["LESSONS"]:
            trace,=(ROOT/"experiments").glob(f"02.{n+1}-*")
            with (trace/"reports"/"summary.csv").open() as f:
                summary={(x["case"],x["tag"]):x for x in csv.DictReader(f)}
            for end,_ in M["collect"](n):
                count=end["copies_per_group"]
                self.assertEqual(end["stage_bytes"],6635520 if count else 0)
                for tag in ("a","b"):
                    row=summary[end["case"],tag]
                    self.assertEqual(float(row["events"])*768,6912+96*count)
                    self.assertEqual(float(row.get("copy_us",0))>0,bool(count))
                for windows in (1,10,100):
                    self.assertAlmostEqual(end[f"estimate_{windows}_ms"],
                                           end["setup_ms"]+windows*.768*end["wall_us"])

    def test_plot(self):
        # Rebuild both panels using the same CSV files as the report.
        plot=run_path(str(ROOT/"scripts/plot_banks_20261220.py"))["plot"]
        self.assertEqual(plot(),(ROOT/"reports/banks-20261220.svg").read_text())
