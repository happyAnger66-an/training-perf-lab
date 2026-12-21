"""验证按卡开关主机复制的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.424-ddp-staging-sides'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage424(unittest.TestCase):
    def test_guard(self):
        # 仅轻卡和前六张重卡互不重叠
        self.assertEqual(MOD['active']('six'),list(range(6)))
        self.assertEqual(MOD['active']('light'),list(range(8,16)))
        self.assertEqual(MOD['active']('cached'),[])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),40)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
