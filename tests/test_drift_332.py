"""验证训练轨迹偏差的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.332-adamw-drift'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage332(unittest.TestCase):
    def test_guard(self):
        # 正负边界及非有限值
        self.assertEqual(MOD['passed'](0.00099),1)
        self.assertEqual(MOD['passed'](0.001),0)
        with self.assertRaises(ValueError):
            MOD['passed'](float('nan'))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),112)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
