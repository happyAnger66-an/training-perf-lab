"""验证随机采样与方向对照的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.433-ddp-shuffle-balance'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage433(unittest.TestCase):
    def test_guard(self):
        # 同一方向下四种装配方式的行数和对端相同
        for policy in ('fixed','alternate'):
            layouts=[MOD['layout']((policy,k),3,2,True) for k in ('pin','loader','temporary','direct')]
            self.assertTrue(all(v==layouts[0] for v in layouts))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),40)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
