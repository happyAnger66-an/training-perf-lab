"""验证动态前缀的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.393-ddp-dynamic-prefix'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage393(unittest.TestCase):
    def test_guard(self):
        self.assertEqual(MOD['LIB']['plan'](([7680],'local'),1,0),[7680,8192,0])

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),48)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
