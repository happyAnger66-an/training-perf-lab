"""验证供数分段的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.487-ddp-staged-microbatches'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage487(unittest.TestCase):
    def test_guard(self):
        # q 的两段必须均分且只在末段同步
        with self.assertRaises(ValueError):
            MOD['memory'](dict(case='q48_loader',spans=[[0,4096]],each=False))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),72)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
