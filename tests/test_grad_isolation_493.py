"""验证基线漂移的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.493-ddp-grad-isolation'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage493(unittest.TestCase):
    def test_guard(self):
        # 一个 64 MiB 平坦存储不符合重建后的 48+16
        with self.assertRaises(ValueError):
            MOD['LIB']['validate'](dict(gradients=16,sizes=[64*2**20],peak=1,allocated=0))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),144)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
