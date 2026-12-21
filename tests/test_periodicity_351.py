"""验证周期性长尾的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.351-ddp-periodicity'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage351(unittest.TestCase):
    def test_guard(self):
        for mode in ['fixed','uniform','rotate']:
            self.assertEqual(sum(MOD['expected'](mode,0,i) for i in range(128)),512)
        self.assertEqual([i for i in range(16) if MOD['expected']('rotate',0,i)],[0,5,10,15])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),48)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
