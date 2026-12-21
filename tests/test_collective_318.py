"""Verify requested NCCL modes and the two independent sweeps."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.318-nccl-algorithms"


class Algorithm(unittest.TestCase):
    def test_replay(self):
        # The replay validates all 64 rank files before computing ratios.
        with TemporaryDirectory() as tmp:
            run_path(str(ROOT/'scripts/analyze.py'))['main'](Path(tmp))
            for name in ('ratios.csv','summary.csv'):
                self.assertEqual((Path(tmp)/name).read_bytes(),(ROOT/'reports'/name).read_bytes())
