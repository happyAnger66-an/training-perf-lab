"""验证优化器实现对照的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.330-adamw-baseline'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage330(unittest.TestCase):
    def test_guard(self):
        # foreach 与 fused 也必须使用相同的每 rank 状态预算
        for mode in ('foreach','fused'):
            self.assertEqual(MOD['moments'](mode,16),128)
            self.assertEqual(MOD['moments'](mode+'_shard',16),8)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),48)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
