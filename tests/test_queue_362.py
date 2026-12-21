"""验证两阶段队列的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.362-ddp-queue-model'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage362(unittest.TestCase):
    def test_guard(self):
        # 两步、两卡，主机每步 1，设备每步 3，第二步暂停 2。
        pauses=[[0,0],[2,0]]
        self.assertEqual(MOD['predict'](1,3,0,pauses)['queue'],0)
        self.assertEqual(MOD['predict'](1,3,1,pauses)['queue'],2)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),136)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
