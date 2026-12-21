"""验证限制未完成主机源的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.427-ddp-pin-credit'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage427(unittest.TestCase):
    def test_guard(self):
        # 十二步、最多两个未完成源，需要验证十次旧事件
        t=dict(cap=2,submitted=12,joins=10)
        MOD['guard'](t,'cap2')
        with self.assertRaises(ValueError):
            MOD['guard'](t,'cap3')

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),36)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
