"""独立复验 FP16 归约次序与非零分量损失。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.326-ddp-scaling-order'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestOrder(unittest.TestCase):
    def test_volume(self):
        # 三种次序保持相同逻辑字节数
        for mode in ['pre','post','scaled']:
            self.assertEqual(MOD['volume'](mode,3),32)
        with self.assertRaises(ValueError):
            MOD['volume']('fp32',3)

    def test_complete(self):
        # 2 平台 × 1 卡数组合 × 3 次序
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'paired.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),6)
            for p in Path(d).glob('*.csv'):
                self.assertEqual(p.read_bytes(),(ROOT/'reports'/p.name).read_bytes())
