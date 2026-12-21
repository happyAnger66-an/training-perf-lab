"""验证轮换等待的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.357-ddp-rank-rotation'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage357(unittest.TestCase):
    def test_guard(self):
        for c in MOD['CASES'][1:]:
            self.assertEqual(sum(MOD['schedule'](c,i,r) for i in range(32) for r in range(16)),32000*int(c[-1]))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),44)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
