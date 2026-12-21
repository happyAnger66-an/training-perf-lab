"""验证保守阈值的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.411-ddp-guarded-schedule'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage411(unittest.TestCase):
    def test_guard(self):
        # 在逻辑估计未触发时，保守阈值应提前重分发
        layout=MOD['layout']
        self.assertEqual(layout(('aligned','guard_budget'),0,0,True)[1],4096)
        self.assertEqual(layout(('aligned','logical_budget'),0,0,True)[1],4352)
        self.assertEqual(layout(('aligned','guard_budget'),0,6,True)[1],4224)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),44)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
