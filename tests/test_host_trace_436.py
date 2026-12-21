"""验证主机分配快照的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.436-ddp-host-allocation-trace'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage436(unittest.TestCase):
    def test_guard(self):
        # 复用十次，应检查等待前后的十个差值
        self.assertEqual(MOD['validate']({'records':[[2,1,3,4]]*12}),[-1]*10)
        with self.assertRaises(ValueError):
            MOD['validate']({'records':[]})

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),28)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
