"""Validate incremental host overhead estimates and the four paired seeds."""
import csv
import io
from pathlib import Path
from runpy import run_path
import unittest

ROOT = Path(__file__).resolve().parents[1]
M = run_path(str(ROOT / "scripts/loader_budget_20261220.py"))


class LoaderBudget(unittest.TestCase):
    def test_boundary(self):
        # Each group delivers eight steps. Only the candidate pays this added time.
        limit = M["limit"](70, 55)
        self.assertAlmostEqual(70 / (55 + limit / 8), 1.03)
        self.assertLess(70 / (55 + (limit + .1) / 8), 1.03)
        self.assertGreater(70 / (55 + (limit - .1) / 8), 1.03)
        self.assertLess(M["limit"](55, 55), 0)

    def test_envelope(self):
        # The lower bound uses the fastest serial and slowest dual round within each seed.
        for lesson in M["LESSONS"]:
            rows = list(M["collect"](lesson))
            self.assertEqual(len(rows), 4)
            self.assertEqual(len({r["seed"] for r in rows}), 4)
            for r in rows:
                self.assertLessEqual(r["envelope_us"], r["limit_us"])
                self.assertAlmostEqual(r["envelope_us"],
                                       M["limit"](r["fast_serial_us"], r["slow_dual_us"]))
                self.assertAlmostEqual(8 * (r["serial_us"] - r["dual_us"]), r["tie_us"])
                self.assertLess(r["limit_us"], r["tie_us"])

    def test_report(self):
        # Reproduce all per-seed budgets from timer records, including the source modes.
        out = io.StringIO()
        M["write"](out)
        self.assertEqual(out.getvalue(), (ROOT / "reports/loader-budget-20261220.csv").read_text())
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual({(r["banks"], r["source"]) for r in rows},
                         {("16", "pinned"), ("16", "pageable"), ("96", "pinned")})
