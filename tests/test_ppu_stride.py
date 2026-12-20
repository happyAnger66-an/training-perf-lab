import csv
import tempfile
import unittest
from pathlib import Path
from runpy import run_path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1] / "experiments/02.6-ppu-stride"


class PpuStrideTests(unittest.TestCase):
    def test_archive(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            run_path(str(ROOT / "scripts/analyze.py"))["analyze"](ROOT / "data", out)
            for name in ("stride.csv", "reuse.csv", "trace.csv"):
                self.assertEqual(
                    (out / name).read_bytes(), (ROOT / "reports" / name).read_bytes()
                )
            run_path(str(ROOT / "scripts/plot.py"))["plot"](out, out / "reuse.svg")
            ElementTree.parse(out / "reuse.svg")
            self.assertEqual(
                (out / "reuse.svg").read_bytes(),
                (ROOT / "figures/reuse.svg").read_bytes(),
            )

    def test_mapping(self):
        # Verify each 16x16 output tile has exactly one writer.
        for rows, cols in [(1, 1), (1, 2), (2, 1), (2, 2)]:
            seen = set()
            for y in range(128 // rows):
                for x in range(128 // cols):
                    for warp in range(4):
                        for i in range(rows):
                            for j in range(cols):
                                key = (
                                    (2 * y + warp // 2) * rows + i,
                                    (2 * x + warp % 2) * cols + j,
                                )
                                self.assertNotIn(key, seen)
                                seen.add(key)
            self.assertEqual(seen, {(y, x) for y in range(256) for x in range(256)})

    def test_speedup_denominator(self):
        for name in ("stride", "reuse"):
            with (ROOT / "reports" / f"{name}.csv").open() as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                control = (
                    rows[1]
                    if name == "reuse"
                    else next(
                        r
                        for r in rows
                        if r["original"] == "False"
                        and r["kernel"] == row["kernel"]
                        and r["pad_a"] == r["pad_b"] == "0"
                    )
                )
                for s in (42, 43):
                    self.assertAlmostEqual(
                        float(row[f"speedup{s}"]),
                        float(control[f"ms{s}"]) / float(row[f"ms{s}"]),
                        places=5,
                    )
