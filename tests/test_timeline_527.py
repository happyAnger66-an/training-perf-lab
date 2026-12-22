"""Validate DDP milestone comparisons and the published timeline."""
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]/'experiments/02.527-ddp-update-timeline'
LAB = run_path(str(ROOT/'scripts/analyze.py'))


class Timeline(unittest.TestCase):
    def test_out_of_order_completion(self):
        trace = dict(gpu=dict(forward=[100],backward=[120],end=[124]),
                     communication=[[[0,4,105,118],[1,4,110,116]]])
        marks = LAB['marks'](dict(trace=trace,buckets=[4,4]),0)
        self.assertEqual(marks,dict(callback=18,backward=20,end=24,drain=2,update=4))

    def test_condition(self):
        values = [dict(callback=1,backward=-1,end=-2),dict(callback=-2,backward=1,end=-3)]
        stats = LAB['count'](values)
        self.assertEqual(stats['early_callback'],1)
        self.assertEqual(stats['later_end_given_callback'],1)
        self.assertEqual(stats['early_backward_given_callback'],0)

    def test_archive(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = LAB['replay'](out)
            self.assertAlmostEqual(rows[-1]['end']-rows[0]['end'],-161.152)
            run_path(str(ROOT/'scripts/plot.py'))['draw'](out)
            for p in (ROOT/'reports').iterdir():
                self.assertEqual(p.read_bytes(),(out/p.name).read_bytes())
        for href in re.findall(r'\]\(([^)]+)\)',(ROOT/'README.md').read_text()):
            self.assertTrue((ROOT/href.split('#')[0]).exists(),href)
