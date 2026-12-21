"""验证主机线程开销的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.338-loader-cpu'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage338(unittest.TestCase):
    def test_guard(self):
        # 已验证工况之外的模式禁止进入复算
        self.assertEqual(MOD['payload']('small'),2)
        self.assertEqual(MOD['payload']('packed'),8<<20)
        with self.assertRaises(ValueError):
            MOD['payload']('missing')

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),28)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
