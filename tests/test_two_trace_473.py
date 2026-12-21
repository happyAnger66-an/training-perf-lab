"""验证双桶事件的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.473-ddp-two-bucket-timeline'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage473(unittest.TestCase):
    def test_guard(self):
        d=MOD['LIB']['decompose']([[0,32,1,2],[1,32,3,6]],[32,32],0,8)
        self.assertEqual((d['holes'],d['multiplicity']),(1,0))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),40)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
