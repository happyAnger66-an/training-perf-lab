"""验证梯度感知峰值的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.495-ddp-peak-model'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage495(unittest.TestCase):
    def test_guard(self):
        # 最大段相同，先后两次的附加项不同
        self.assertEqual(MOD['model'](1024,'N'),(288,352))
        self.assertEqual(MOD['model'](3072,'N'),(288,288))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),6)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
