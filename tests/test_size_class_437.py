"""验证规格峰值预测的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.437-ddp-size-class-model'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage437(unittest.TestCase):
    def test_guard(self):
        # 不同规格在一个额度下的单批最大与分组累计不同
        self.assertEqual(MOD['forecast']([7168,1024],1),(48<<20,54<<20))
        self.assertEqual(MOD['forecast']([7168,1024],2),(54<<20,54<<20))
        with self.assertRaises(ValueError):
            MOD['forecast']([1024],2)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),4)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
