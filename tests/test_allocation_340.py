"""验证数据输出的因子对照的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.340-loader-allocation'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage340(unittest.TestCase):
    def test_guard(self):
        # 输出是否共享由存储策略决定
        self.assertEqual(MOD['payload']('reuse_copy'),8<<20)
        self.assertEqual(MOD['payload']('new_index'),8<<20)
        with self.assertRaises(ValueError):
            MOD['payload']('invalid')

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),20)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
