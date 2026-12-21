"""验证每段同步的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.482-ddp-sync-order'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage482(unittest.TestCase):
    def test_guard(self):
        # 两次同步下应观察到两个完整桶序列
        with self.assertRaises(ValueError):
            MOD['check'](dict(case='ab48',rows=4096,spans=[[0,1024],[1024,4096]],calls=2,buckets=[48,16]))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),96)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
