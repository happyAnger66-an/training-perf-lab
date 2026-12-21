"""验证预取时间轴的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.414-ddp-prefetch-events'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage414(unittest.TestCase):
    def test_guard(self):
        # 生产区间完全落在上一步训练内，共有 11 个有效交集
        ts=[[10*i-5,10*i-2,10*i,10*i+1,10*i+9] for i in range(12)]
        self.assertEqual(MOD['intervals'](ts),[3,1,8,3])
        ts[2][3]=2
        with self.assertRaises(ValueError):
            MOD['intervals'](ts)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),32)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
