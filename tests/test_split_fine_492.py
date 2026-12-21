"""验证非对齐复核的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.492-ddp-split-holdout'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage492(unittest.TestCase):
    def test_guard(self):
        # 非 16 对齐的切分也不能遗失尾部行
        self.assertEqual(MOD['LIB']['split']('m2516N'),[[0,2516],[2516,4096]])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),72)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
