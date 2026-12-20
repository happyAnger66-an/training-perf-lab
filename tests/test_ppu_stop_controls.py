"""Check each stopping decision and recompute wall-time and GEMM summaries."""
import csv
import io
from pathlib import Path
from runpy import run_path
import unittest

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT/"scripts/stopping_20261220.py"))


class StopControls(unittest.TestCase):
    def test_summaries(self):
        # Rebuild from the independently replayed per-lesson CSV files.
        for key in ("counts","outcomes"):
            out=io.StringIO()
            M["write"](out,M[key])
            self.assertEqual(out.getvalue(),(ROOT/"reports"/f"stop-{key}-20261220.csv").read_text())

    def test_raw_counts(self):
        # Cross-check aggregated medians against raw repeat counts.
        with (ROOT/"reports/overnight-20261220-r01-514.csv").open() as f:
            index={r["lesson"]:r for r in csv.DictReader(f)}
        for r in M["counts"]():
            v=index[f'02.{r["lesson"]}']
            self.assertEqual(int(v["timed_gemms"]),r["timed_gemms"])
            self.assertEqual(int(v["windows"]),r["steady"]+r["short"]+r["online"])

    def test_first_hit(self):
        # Changing the test set cannot change the first qualifying validation point.
        for n in M["LESSONS"]:
            windows=M["read"](n,"windows")
            for row in M["read"](n,"stopping"):
                valid=[int(x["steps"]) for x in windows if x["seed"]==row["seed"] and
                       x["case"]==row["case"] and float(x["valid"])<=.23]
                self.assertEqual(int(row["steps"]),min(valid,default=0))
                self.assertEqual(int(row["confirmed"]),int(bool(valid) and float(row["test"])<=.23))

    def test_device_results(self):
        # Confirm the saved reference at the actual stop, never a later successful step.
        for n in M["LESSONS"]:
            if n<257:
                continue
            windows={(x["seed"],x["case"],x["steps"]):x for x in M["read"](n,"windows")}
            for row in M["read"](n,"online"):
                ref=windows[row["seed"],row["case"],row["steps"]]
                self.assertEqual(row["test"],ref["test"])
                self.assertEqual(row["valid"],ref["valid"])
                if row["mode"] not in ("half","quarter","eighth"):
                    self.assertLess(float(row["max_abs"]),1.e-5)
                self.assertEqual(int(row["confirmed"]),int(row["hit"]=="1" and float(ref["test"])<=.23))

    def test_plot(self):
        # The common 12 horizons are plotted for both decay schedules.
        import xml.etree.ElementTree as ET
        chart=run_path(str(ROOT/"scripts/plot_stopping_20261220.py"))["plot"]()
        self.assertEqual(chart,(ROOT/"reports/stopping-20261220.svg").read_text())
        self.assertEqual(len(ET.fromstring(chart).findall("{*}circle")),24)
