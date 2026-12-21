"""验证权重分配核对的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.389-ddp-weight-ledger'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage389(unittest.TestCase):
    def test_guard(self):
        rows=[[i,5<<20,4718592] for i in range(16)]
        self.assertEqual(MOD['extra'](rows,1,1536),7.5)
        with self.assertRaises(ValueError):
            MOD['extra'](rows[1:],1,1536)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),24)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
