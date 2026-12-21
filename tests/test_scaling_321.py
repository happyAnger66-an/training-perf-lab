"""Verify fixed and scaled global batch throughput formulas and DDP evidence."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.321-ddp-scaling"
A=run_path(str(ROOT/'scripts/analyze.py'))


class Scaling(unittest.TestCase):
    def test_units(self):
        # Doubling devices while keeping step time constant has different meanings.
        self.assertEqual(A["scaling"](100,100,16,"strong"),(1,0.5))
        self.assertEqual(A["scaling"](100,100,16,"weak"),(2,1))

    def test_replay(self):
        # Only compare fully checked data and consistent bucket layouts.
        with TemporaryDirectory() as tmp:
            A['main'](Path(tmp))
            for name in ('raw.csv','scaling.csv'):
                self.assertEqual((Path(tmp)/name).read_bytes(),(ROOT/'reports'/name).read_bytes())
