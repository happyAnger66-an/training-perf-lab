"""DDP 累积的实测调用次数、精度门槛与复算。"""
import csv
import runpy
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.323-ddp-accumulation'
MOD=runpy.run_path(str(ROOT/'scripts/analyze.py'))


class TestAccum(unittest.TestCase):
    def test_counts(self):
        # K=4 时最后同步只能出现三个实际归约
        with self.assertRaises(ValueError):
            MOD['gate'](4,'last',12,0.0)
        MOD['gate'](4,'each',12,0.0)

    def test_accuracy(self):
        # 同一分块的相对更新误差越界和 NaN 都拒绝
        for error in (0.002,float('nan')):
            with self.assertRaises(ValueError):
                MOD['gate'](2,'last',3,error)

    def test_replay(self):
        # 两平台、两种拓扑和三组 K
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'paired.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),12)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
