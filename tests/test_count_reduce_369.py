"""验证全局行数动态归约的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.369-ddp-count-reduce'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage369(unittest.TestCase):
    def test_guard(self):
        totals=[sum(MOD['size'](j,r) for r in range(16)) for j in range(32)]
        self.assertGreater(len(set(totals)),1)
        self.assertTrue(all(0<n<32768 for n in totals))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),20)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
