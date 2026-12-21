"""验证双机重分发的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.401-ddp-cross-redistribution'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage401(unittest.TestCase):
    def test_guard(self):
        self.assertEqual(MOD['LIB']['plan'](([0],[7168],'direct'),1,0,False),[4096,8192,0,7168,0,'direct'])
        self.assertEqual(MOD['LIB']['plan'](([0],[7168],'local'),0,0,True),[0,7168,8,7168,8,'local'])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),52)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
