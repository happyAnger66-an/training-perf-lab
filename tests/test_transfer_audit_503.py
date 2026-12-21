"""验证跨条件误差的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.503-ddp-peak-transfer-audit'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage503(unittest.TestCase):
    def test_guard(self):
        x=dict(p='h',cut='2048',policy='Z')
        v=[dict(x,allocated=i) for i in (170,172)]
        self.assertEqual(MOD['corrected'](x,v),219)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),24)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
