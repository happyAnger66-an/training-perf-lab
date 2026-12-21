"""验证AdamW 分片的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.328-adamw-ownership'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage328(unittest.TestCase):
    def test_guard(self):
        # 16 卡按层均分，矩总量按每卡核算
        self.assertEqual(MOD['moments']('gather',16),8)
        self.assertEqual(MOD['moments']('full',8),128)
        with self.assertRaises(ValueError):
            MOD['moments']('bcast',32)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),24)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
