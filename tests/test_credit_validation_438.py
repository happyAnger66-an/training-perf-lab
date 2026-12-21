"""验证新形状验证的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.438-ppu-credit-validation'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage438(unittest.TestCase):
    def test_guard(self):
        # 五个额度均覆盖两个方向，含同一分配边界的两边
        self.assertEqual(sum('_cap' in k for k in MOD['CASES']),10)
        self.assertTrue({6143,6145}<=set(MOD['SIZES']))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),5)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
