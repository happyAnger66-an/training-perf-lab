"""验证首次选择同步的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.515-ddp-selective-sync'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage515(unittest.TestCase):
    def test_guard(self):
        self.assertEqual([len(MOD['expected'](s,8)) for s in 'NZGES'],[24,24,38,192,26])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),44)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
