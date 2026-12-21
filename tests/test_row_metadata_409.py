"""验证行数计划通信的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.409-ppu-row-metadata'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage409(unittest.TestCase):
    def test_guard(self):
        self.assertEqual(len(MOD['CASES']),8)
        self.assertEqual(MOD['DYN']['layout'](('aligned','budget'),0,3,True)[-1],'direct')

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),16)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
