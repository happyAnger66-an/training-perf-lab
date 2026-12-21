"""Inspect DDP bucket replay, size mismatches, and accuracy gate."""
from tempfile import TemporaryDirectory
from pathlib import Path
from runpy import run_path
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.320-ddp-buckets"
A=run_path(str(ROOT/'scripts/analyze.py'))


class Buckets(unittest.TestCase):
    def test_bucket(self):
        # A 25 MiB target leads to 28+28+8 MiB with 4 MiB indivisible matrices.
        r=dict(us=[1]*7,buckets=[28<<20,28<<20,8<<20],rel_l2=0,initial=2,final=1)
        self.assertEqual(A['group']([r])['sizes_MiB'],'28+28+8')
        with self.assertRaises(ValueError):
            A['check'](dict(r,rel_l2=1e-3))
        with self.assertRaises(ValueError):
            A['group']([r,dict(r,buckets=[64<<20])])

    def test_replay(self):
        # Compare every rank and aggregate record.
        with TemporaryDirectory() as tmp:
            A['main'](Path(tmp))
            for name in ('summary.csv','paired.csv'):
                self.assertEqual((Path(tmp)/name).read_bytes(),(ROOT/'reports'/name).read_bytes())
