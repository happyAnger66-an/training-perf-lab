"""验证周期调度的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.446-ddp-cycle-plan'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage446(unittest.TestCase):
    def test_guard(self):
        m=MOD['M']
        with self.assertRaises(ValueError):
            m['plan']([4200]*5)
        seq=(4100,6800,7100,5500,4140,6999,5000,6300)
        self.assertEqual(MOD['brute'](seq),m['peak'](m['plan'](seq)))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),6)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
