"""验证部分重平衡的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.406-ddp-partial-balance'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage406(unittest.TestCase):
    def test_guard(self):
        self.assertEqual(MOD['layout'](MOD['CASES']['7168_to5376'],0,0,True)[:3],[0,5376,4])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),48)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
