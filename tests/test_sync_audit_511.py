"""验证额外同步与预算的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.511-ddp-sync-audit'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage511(unittest.TestCase):
    def test_guard(self):
        self.assertTrue(MOD['faster']([1.01,1.1],[5,6]))
        self.assertFalse(MOD['faster']([1.01,1.1],[4,6]))
        self.assertIsNone(MOD['select']([dict(worst=260.01)]))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),24)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
