"""验证提交顺序的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.459-ddp-issue-order'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage459(unittest.TestCase):
    def test_guard(self):
        self.assertEqual(set(p for p,t in MOD['POLICY'].values()),{'early','late','forward','backward'})
        self.assertFalse(any(t for p,t in MOD['POLICY'].values()))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),44)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
