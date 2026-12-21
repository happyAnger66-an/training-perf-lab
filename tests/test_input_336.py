"""验证DDP 输入分段的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.336-ddp-input-stages'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage336(unittest.TestCase):
    def test_guard(self):
        # 尾延迟使用最近秩，检查缺失
        self.assertEqual(MOD['p95'](list(range(1,21))),19)
        with self.assertRaises(ValueError):
            MOD['p95']([])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),20)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
