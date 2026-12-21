"""不等批次 DDP 的解析梯度与实测复核。"""
from runpy import run_path
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.327-ddp-weighting'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestWeight(unittest.TestCase):
    def test_masked(self):
        # 两个 rank 的非空标签总和 82，有效数 14
        self.assertAlmostEqual(MOD['expected']([(0,2),(4,8)],'global'),-82/14)
        self.assertEqual(MOD['expected']([(2,6),(2,6)],'equal'),-4)

    def test_groups(self):
        # 四种分布、三种方案、两平台
        self.assertEqual(len(MOD['measure']()),24)
