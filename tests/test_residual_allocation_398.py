"""验证残差请求与分配差额的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.398-ppu-residual-allocation'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage398(unittest.TestCase):
    def test_guard(self):
        entries=[[i,0,0,2<<20,2<<20] for i in range(16)]
        self.assertEqual(MOD['activation'](entries,'head',1<<20),(8,9))
        self.assertEqual(MOD['activation'](entries,'plain',1<<20),(16,15))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),16)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
