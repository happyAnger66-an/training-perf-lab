"""验证轮换输入与锁页策略的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.430-ddp-host-policy'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage430(unittest.TestCase):
    def test_guard(self):
        # 交替时每个进程每两步恰好一次为重卡
        for rank in range(16):
            self.assertEqual(sum(MOD['layout'](('alternate','slot2'),rank,i,True)[0] for i in range(2)),4096)
        self.assertEqual(len(MOD['CASES']),10)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),40)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
