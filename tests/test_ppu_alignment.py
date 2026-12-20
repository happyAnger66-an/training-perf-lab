import csv
import json
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

LAB = Path(__file__).resolve().parents[1] / "experiments/02.5-ppu-gemm"


def script(name):
    return run_path(str(LAB / "scripts" / f"{name}.py"))


class AlignmentTests(unittest.TestCase):
    def test_rebuild(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            script("analyze")["rebuild"](LAB.parent, out)
            script("communication")["rebuild"](out)
            script("check")["rebuild"](LAB.parent, out)
            script("plot")["render"](out, out / "profile.svg")
            self.assertEqual(len(list(out.iterdir())), 8)
            for f in out.iterdir():
                archive = (
                    LAB / ("figures" if f.suffix == ".svg" else "reports") / f.name
                )
                self.assertEqual(archive.read_bytes(), f.read_bytes(), f.name)

    def test_ratio_and_predictions(self):
        with (LAB / "reports/profile.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 10)
        for r in rows:
            self.assertAlmostEqual(
                float(r["h200_over_ppu"]),
                float(r["ppu_us"]) / float(r["h200_us"]),
                places=4,
            )
        estimate = script("predict")["estimate"]
        p = estimate(256, 16, "all_reduce")
        self.assertEqual(p["payload_MiB"], 2)
        self.assertAlmostEqual(p["communication_us"], 29.8995 + (55.1891 - 29.8995) / 3)
        self.assertEqual(estimate(256, 16, "all_gather")["payload_MiB"], 32)
        self.assertEqual(
            estimate(512, 32, "reduce_scatter")["communication_us"], 34.7996
        )
        self.assertIsNone(estimate(384, 8, "all_to_all")["calibrated_serial_us"])
        with self.assertRaises(ValueError):
            estimate(1, 16, "all_reduce")
        check = json.loads((LAB / "reports/check16.json").read_text())
        self.assertLess(abs(check["error_pct"]["calibrated_serial_us"]), 5)
