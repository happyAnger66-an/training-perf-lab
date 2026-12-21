"""DDP 通信压缩分析，校验重复实验、数值和通信量。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.324-ddp-compression'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestCompression(unittest.TestCase):
    def test_contract(self):
        # 每步三个桶，半精度逻辑体积 32 MiB，原生和 FP32 为 64 MiB
        self.assertEqual(MOD['volume']('bf16',3),32)
        self.assertEqual(MOD['volume']('fp32',3),64)
        with self.assertRaises(ValueError):
            MOD['volume']('native',2)

    def test_complete(self):
        # 2 平台 × 2 卡数 × 2 行数 × 3 种 hook，复验归档
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'paired.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),24)
            for p in Path(d).glob('*.csv'):
                self.assertEqual(p.read_bytes(),(ROOT/'reports'/p.name).read_bytes())
