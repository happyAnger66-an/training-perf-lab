"""验证连续重批控制的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.432-ddp-host-bursts'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage432(unittest.TestCase):
    def test_guard(self):
        # 各卡同等数量的重批，每个时间点每一侧都有四张重卡
        for case in MOD['CASES'].values():
            grid=[[MOD['layout'](case,r,i,True)[0]==0 for i in range(12)] for r in range(8)]
            self.assertEqual([sum(v) for v in grid],[6]*8)
            self.assertEqual([sum(col) for col in zip(*grid)],[4]*12)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),48)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
