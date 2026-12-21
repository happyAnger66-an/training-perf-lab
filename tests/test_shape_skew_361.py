"""验证不等行数的覆盖及补齐的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.361-ddp-shape-skew'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage361(unittest.TestCase):
    def test_guard(self):
        self.assertEqual(MOD['check_pair']([0,3072,3072],[3072,4096,3072]),6144)
        with self.assertRaises(ValueError):
            MOD['check_pair']([0,3072,3072],[3000,4096,2048])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),28)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
