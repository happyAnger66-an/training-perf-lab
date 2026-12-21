"""验证跨机重分发双槽的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.413-ddp-input-pipeline'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage413(unittest.TestCase):
    def test_guard(self):
        # 同一步两端合计 8192 行，均分后的有效区间首尾相连
        for case in MOD['CASES'].values():
            for i in range(12):
                a,b=[MOD['layout'](case,r,i,True) for r in (1,9)]
                self.assertEqual((a[1],b[0],a[4],b[4]),(4096,4096,9,1))
                self.assertEqual(a[3],b[3])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),48)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
