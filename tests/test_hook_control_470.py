"""验证钩子对照的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.470-ddp-hook-controls'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage470(unittest.TestCase):
    def test_guard(self):
        x=MOD['decompose']([[0,4,1,6],[1,4,3,8]],[4,4],0,10)
        self.assertEqual((x['union'],x['interval_sum'],x['tail']),(7,10,5))
        with self.assertRaises(ValueError):
            MOD['decompose']([[0,4,2,1]],[4],0,3)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),48)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
