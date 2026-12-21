"""验证逐步排空的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.345-ddp-drain'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage345(unittest.TestCase):
    def test_guard(self):
        # 128 个计时步恰好包含 8 次额外等待
        self.assertEqual(sum(MOD['expected']('burst',0,i) for i in range(128)),192)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),24)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
