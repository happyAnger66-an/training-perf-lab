"""验证联合预算的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.387-ddp-joint-budget'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage387(unittest.TestCase):
    def test_guard(self):
        rows=[dict(valid=1,ratio=k,step_us=3-k) for k in [1,1.25,1.5]]
        self.assertEqual(MOD['winner'](rows,1.25),rows[1])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),40)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
