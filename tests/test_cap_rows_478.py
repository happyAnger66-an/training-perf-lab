"""验证驻留输入行数的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.478-ddp-bucket-rows'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage478(unittest.TestCase):
    def test_guard(self):
        # 检查事件顺序不变量，包括跨步骤边界
        with self.assertRaises(ValueError):
            MOD['check_time'](dict(forward=[1,2],backward=[3,4]),2)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),112)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
