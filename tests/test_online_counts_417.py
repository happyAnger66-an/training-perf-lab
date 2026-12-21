"""验证动态计数的全流程的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.417-ddp-online-counts'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage417(unittest.TestCase):
    def test_guard(self):
        # 错峰序列必须包含无需搬运的步和最大消息
        rows=[MOD['layout'](('mixed','direct'),0,i,True)[3] for i in range(12)]
        self.assertEqual((min(rows),max(rows)),(4096,6656))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),32)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
