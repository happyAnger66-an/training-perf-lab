"""验证锁页数据迭代的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.418-ddp-loader-transfer'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage418(unittest.TestCase):
    def test_guard(self):
        # 三类 DataLoader 每个策略都使用相同的重分发输入
        for prefix in ('mixed','heavy'):
            for mode in ('loader','pageable','pin'):
                self.assertEqual(MOD['CASES'][prefix+'_'+mode],(prefix,'direct'))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),40)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
