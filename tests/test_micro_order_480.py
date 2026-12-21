"""验证微批顺序的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.480-ddp-microbatch-order'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage480(unittest.TestCase):
    def test_guard(self):
        # 每段覆盖一次，调换顺序必须反映在元数据中
        with self.assertRaises(ValueError):
            MOD['check'](dict(case='s48',rows=4096,spans=[[0,1024],[1024,4096]]))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),64)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
