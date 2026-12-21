"""验证不同损失分母的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.365-ddp-denominators'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage365(unittest.TestCase):
    def test_guard(self):
        f=MOD['CORE']['weights']
        self.assertEqual(f([[0,3584],[0,512]],'local'),[1,1])
        self.assertEqual(f([[0,3584],[0,512]],'micro'),[4/7,4])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),40)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
