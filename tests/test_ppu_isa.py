"""Check legal reuse and timing reproducibility for 02.12."""
import tempfile
import unittest
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[1]/"experiments/02.12-ppu-isa"


class PipelineTests(unittest.TestCase):
    def test_schedules(self):
        for slots, distance, keep in [(3,2,1), (4,3,2), (4,3,1), (4,2,1)]:
            ready, inflight = {0: 0}, list(range(1, distance))
            cur = 0
            for i in range(256):
                self.assertEqual(cur, i % slots)
                future = i + distance
                if future < 256:
                    dst = (cur + distance) % slots
                    self.assertNotIn(dst, ready)
                    self.assertNotIn(dst, [t % slots for t in inflight])
                    if distance == slots-1:
                        self.assertEqual(dst, cur-1 if cur else slots-1)
                    inflight.append(future)
                self.assertEqual(ready.pop(cur), i)
                while len(inflight) > (keep if future < 256 else 0):
                    t = inflight.pop(0)
                    ready[t % slots] = t
                cur = 0 if cur+1 == slots else cur+1
            self.assertFalse(ready or inflight)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            mod = run_path(str(ROOT/"scripts/analyze.py"))
            for src, reports, seeds in [("data", "reports", (42,43)),
                                        ("data-repeat", "reports/repeat", (142,143))]:
                mod["analyze"](ROOT/src, dest, seeds)
                for name in ("summary.csv", "loop.csv"):
                    self.assertEqual((dest/name).read_bytes(), (ROOT/reports/name).read_bytes())
            self.assertEqual((ROOT/"data/isa.txt").read_bytes(), (ROOT/"data-repeat/isa.txt").read_bytes())
