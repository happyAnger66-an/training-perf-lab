"""验证目标偏置的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.368-ddp-data-bias'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage368(unittest.TestCase):
    def test_guard(self):
        self.assertEqual([MOD['split']('mixed',j) for j in range(2)],[3584,2048])
        self.assertEqual(MOD['CORE']['weights']([[3584,4096],[3584,4096]],'local'),[4,4])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),40)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
