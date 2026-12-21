"""验证相邻双批的主机预测的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.434-ddp-host-credit-model'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage434(unittest.TestCase):
    def test_guard(self):
        # 仅相邻的两份可能同时存活，不应相加不相邻的两个峰值
        self.assertEqual(MOD['adjacent']([42<<20,6<<20,42<<20]),48)
        with self.assertRaises(ValueError):
            MOD['adjacent']([8])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),48)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
