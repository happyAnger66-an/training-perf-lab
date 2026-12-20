"""Check direct-write data movement and archived dual-stream measurements."""
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.24-ppu-direct"
M=run_path(str(ROOT/"scripts/analyze.py"))


class DirectTests(unittest.TestCase):
    def test_traffic(self):
        # Count copy payload only, excluding the compulsory input matrices.
        for mode,n,mib in [("g",4,32),("stage_x",4,32),("gx",0,0),("x",4,64),
                           ("pack",8,96),("early",8,96)]:
            self.assertEqual(M["traffic"]((1024,4096,8192,2048),mode),(n,mib*2**20))

    def test_replay(self):
        # Both builds and all seeds must reproduce the stored gates.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("gates.csv","comparison.csv","events.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
