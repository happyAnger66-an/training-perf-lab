"""验证视图起始状态的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.490-ddp-preserved-views'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage490(unittest.TestCase):
    def test_guard(self):
        # Z 在测量开始时必须已经持有两个梯度桶视图
        with self.assertRaises(ValueError):
            MOD['check'](dict(case='q48Z_e001',clear=False,view=True,storages=[]))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),44)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
