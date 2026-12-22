"""验证逐卡空闲复测的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.520-idle-collectives'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage520(unittest.TestCase):
    def test_guard(self):
        rows=[[str(i),'ZW-M890P','1','0'] for i in range(8)]
        self.assertEqual(MOD['idle'](rows,'p'),1)
        for value in ('1','N/A'):
            rows[3][-1]=value
            with self.assertRaises(ValueError):
                MOD['idle'](rows,'p')
        with self.assertRaises(ValueError):
            MOD['idle'](rows[:3],'p')

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),56)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
