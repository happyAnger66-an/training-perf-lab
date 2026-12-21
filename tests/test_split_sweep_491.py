"""验证切分预测的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.491-ddp-split-sweep'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage491(unittest.TestCase):
    def test_guard(self):
        # N 的后一段携带 64 MiB，Z 预期复用已有桶
        self.assertEqual([MOD['predict'](2048,s) for s in 'NZ'],[282,218])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),60)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
