"""DDP 梯度存储观测和峰值基准。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.325-ddp-bucket-storage'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestGradStorage(unittest.TestCase):
    def test_peaks(self):
        # 基线改变时需同时保留绝对峰值
        self.assertEqual(MOD['deltas'](100,36,171),(71,135))
        with self.assertRaises(ValueError):
            MOD['deltas'](100,36,90)

    def test_replay(self):
        # 双平台两拓扑，2×2×2，双种子
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),64)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
