"""验证分段峰值预测的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.377-ddp-memory-model'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage377(unittest.TestCase):
    def test_guard(self):
        self.assertEqual(MOD['predict']('tail',8),(406,444,444))
        with self.assertRaises(ValueError):
            MOD['predict']('head',5)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),4)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
