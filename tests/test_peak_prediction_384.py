"""验证峰值预测的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.384-ddp-peak-prediction'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage384(unittest.TestCase):
    def test_guard(self):
        self.assertEqual(MOD['predict']('head','square',7168,1024)['peak'],408)
        self.assertEqual(MOD['predict']('plain','manual',7168,1024)['peak'],562)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),2)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
