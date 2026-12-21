"""验证分桶迁移的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.484-ddp-bucket-selection'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage484(unittest.TestCase):
    def test_guard(self):
        # 在同一候选集上选 11 ms 相对最优 10 ms 的损失为 10%
        self.assertAlmostEqual(MOD['penalty']({32:10,48:12,60:15,64:11},64),10)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),12)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
