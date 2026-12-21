"""验证扁平参数分片的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.329-flat-optimizer'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage329(unittest.TestCase):
    def test_guard(self):
        # 16 卡两种分片归约的输出量不同，环形模型按单方向计
        self.assertEqual(MOD['traffic']('rs',16),(4,120))
        self.assertEqual(MOD['traffic']('ar',16),(64,180))
        self.assertEqual(MOD['traffic']('full',8),(64,112))
        with self.assertRaises(ValueError):
            MOD['traffic']('rs',32)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),24)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
