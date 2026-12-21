"""验证双平台信用上限的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.440-ddp-credit-validation'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage440(unittest.TestCase):
    def test_guard(self):
        with self.assertRaises(ValueError):
            MOD['metrics']({'case':'fixed_cap2','trace':dict(cap=2,joins=9,submitted=12)})

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),10)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
