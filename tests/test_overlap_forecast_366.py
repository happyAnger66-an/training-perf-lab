"""验证简化式预测的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.366-ddp-overlap-prediction'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage366(unittest.TestCase):
    def test_guard(self):
        with tempfile.TemporaryDirectory() as d:
            MOD['PLAN']['main'](Path(d))
            self.assertEqual((Path(d)/'frozen.csv').read_bytes(),(ROOT/'reports/frozen.csv').read_bytes())
        self.assertEqual(sum(MOD['schedule']('before7',i,0) for i in range(28)),28000)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),60)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
