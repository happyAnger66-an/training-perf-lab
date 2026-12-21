"""验证预取线程复测的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.420-ddp-loader-thread-replay'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage420(unittest.TestCase):
    def test_guard(self):
        # 两种行数模式，各有三个后台预取深度
        self.assertEqual(len(MOD['CASES']),10)
        self.assertEqual(sum('_bg' in c for c in MOD['CASES']),6)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),40)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
