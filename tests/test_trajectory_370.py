"""验证梯度偏差分解的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.370-ddp-bias-trajectory'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage370(unittest.TestCase):
    def test_guard(self):
        self.assertEqual(MOD['decompose'](1,3,2,1)['angular_share'],0)
        self.assertEqual(MOD['decompose'](1,1,2,-1)['angular_share'],1)
        with self.assertRaises(ValueError):
            MOD['decompose'](1,1,2,1)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),160)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
