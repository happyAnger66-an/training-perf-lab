"""验证DDP 数据供给的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.334-ddp-loader'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage334(unittest.TestCase):
    def test_guard(self):
        # 每节点八个进程，预取只计算样本负载
        self.assertEqual(MOD['budget'](2),256)
        self.assertEqual(MOD['budget'](0),0)
        with self.assertRaises(ValueError):
            MOD['budget'](-1)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),40)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
