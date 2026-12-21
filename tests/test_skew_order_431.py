"""验证在线按行分配的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.431-ddp-skew-order'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage431(unittest.TestCase):
    def test_guard(self):
        # 贪心只看过去累计分差，第一对首两次分流方向相反
        self.assertEqual([MOD['direction']('greedy',0,i) for i in (0,1)],[0,1])
        for k in range(8):
            for i in range(12):
                pair=[MOD['layout'](('greedy','pin'),r,i,True) for r in (k,k+8)]
                self.assertEqual(sum(s[0] for s in pair),4096)
                self.assertEqual(pair[0][3],pair[1][3])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),48)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
