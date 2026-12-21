"""验证独立换核的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.456-affinity-core-holdout'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage456(unittest.TestCase):
    def test_guard(self):
        MOD['check'](dict(cpus=[99,35],nodes=2),'p',0)
        with self.assertRaises(ValueError):
            MOD['check'](dict(cpus=[72,8],nodes=2),'p',0)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),32)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
