"""验证双槽调度边界的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.435-ddp-pair-planning'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage435(unittest.TestCase):
    def test_guard(self):
        # 每一对都要满足预算并在对换两端后保持目标不变
        for pair in range(8):
            costs=[]
            for policy in ('mean','burst'):
                bits=MOD['choose'](policy,pair)
                loads=[(1-2*b)*(MOD['SIZES'][(i+pair)%12]-4096) for i,b in enumerate(bits)]
                cost=MOD['score'](loads)
                self.assertEqual(cost,MOD['score']([-d for d in loads]))
                costs.append(cost)
            self.assertLessEqual(costs[1][0],12*512)
            self.assertLessEqual(costs[0][0],costs[1][0])
            self.assertLessEqual(costs[1][1],costs[0][1])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),64)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
