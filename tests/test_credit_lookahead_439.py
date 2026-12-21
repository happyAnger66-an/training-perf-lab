"""验证后台线程前瞻与在途额度的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.439-ppu-credit-lookahead'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage439(unittest.TestCase):
    def test_guard(self):
        # 单线程预取深度小于六批额度，所有配置都要有两个布局
        self.assertEqual(sorted(MOD['DEPTH'].values()),[1,2,3,5])
        for mode in MOD['DEPTH']:
            self.assertIn('alternate_'+mode,MOD['CASES'])
            self.assertIn('fixed_'+mode,MOD['CASES'])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),16)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
