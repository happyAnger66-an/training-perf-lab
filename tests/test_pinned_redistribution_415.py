"""验证锁页输入预算的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.415-ddp-pinned-redistribution'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage415(unittest.TestCase):
    def test_guard(self):
        # 一对共 8192 行，重卡最多需要转发 18 MiB
        s=MOD['layout'](('heavy','direct'),0,0,True)
        self.assertEqual((s[3]-s[1])*6*1024,18*2**20)
        self.assertEqual(s[4],8)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),32)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
