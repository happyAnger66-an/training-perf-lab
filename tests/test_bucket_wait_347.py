"""验证桶时间交集的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.347-ddp-bucket-wait'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage347(unittest.TestCase):
    def test_guard(self):
        # 交错区间和嵌套区间都只计一次
        self.assertEqual(MOD['union']([(1,10),(2,4),(3,12),(15,19)]),15)
        with self.assertRaises(ValueError):
            MOD['union']([(9,1)])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),24)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
