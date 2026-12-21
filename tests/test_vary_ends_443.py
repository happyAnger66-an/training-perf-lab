"""验证变长端点的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.443-ddp-variable-ends'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage443(unittest.TestCase):
    def test_guard(self):
        for i in range(12):
            a,b=[MOD['layout'](('alternate','ends'),r,i,True) for r in [0,8]]
            self.assertEqual((a[0]+b[0],a[3]),(4096,b[3]))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),64)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
