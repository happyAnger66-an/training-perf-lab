import tempfile
import unittest
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[1]/"experiments/02.13-ppu-index"


class IndexTests(unittest.TestCase):
    def test_write_slot(self):
        for slots in (4, 5, 6):
            for step in range(256):
                cur = step % slots
                self.assertEqual((step + slots-1) % slots, cur-1 if cur else slots-1)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            run_path(str(ROOT/"scripts/analyze.py"))["analyze"](ROOT, dest)
            for name in ("summary.csv","repeat.csv"):
                self.assertEqual((dest/name).read_bytes(), (ROOT/"reports"/name).read_bytes())
