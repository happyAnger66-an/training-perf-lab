"""验证单 rank 预取的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.344-ddp-prefetch'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage344(unittest.TestCase):
    def test_guard(self):
        # 仅 0 号 rank 每 16 步注入一次，持续组每步都注入
        self.assertEqual(MOD['expected']('burst',0,10),24)
        self.assertEqual(MOD['expected']('burst',1,10),0)
        self.assertEqual(MOD['expected']('steady',0,7),14)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),24)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
