"""验证共享内存周转的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.339-loader-storage'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage339(unittest.TestCase):
    def test_guard(self):
        # 三种数据路径都需完整上传
        for mode in ('fresh','shared','cached'):
            self.assertEqual(MOD['payload'](mode),8<<20)
        with self.assertRaises(ValueError):
            MOD['payload']('invalid')

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),16)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
