"""验证线程复用的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.421-ddp-pin-lifetime'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage421(unittest.TestCase):
    def test_guard(self):
        # 首批与稳定取数分开，拒绝缺失的提交
        t=dict(fetch=[3000]+[1000]*11,submit=[2000]*12,tail=500,work=4000,calls=12)
        row=dict(trace=t,total=80,case="mixed_keep1")
        self.assertEqual(MOD['stats'](row)['first_us'],3)
        self.assertEqual(MOD['stats'](row)['rest_us'],1)
        t['submit'].pop()
        with self.assertRaises(ValueError):
            MOD['stats'](row)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),48)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
