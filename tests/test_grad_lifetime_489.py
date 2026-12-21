"""验证梯度存储的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.489-ddp-grad-lifetime'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage489(unittest.TestCase):
    def test_guard(self):
        # 16 层的梯度不能只覆盖 48 MiB
        with self.assertRaises(ValueError):
            MOD['validate'](dict(gradients=16,sizes=[48*2**20],peak=1,allocated=0))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),144)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
