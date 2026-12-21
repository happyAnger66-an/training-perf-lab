"""验证同奇偶交换的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.444-ddp-reorder-ends'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage444(unittest.TestCase):
    def test_guard(self):
        for r in range(16):
            def rows(policy):
                return sorted((s[0],s[3]) for s in (MOD['layout']((policy,'packed'),r,i,True) for i in range(12)))
            self.assertEqual(rows('alternate'),rows('swap'))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),72)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
