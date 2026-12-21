"""验证DDP 拷贝流的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.335-ddp-copy-stream'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage335(unittest.TestCase):
    def test_guard(self):
        # 单槽和双槽分别需 8、16 MiB 目标张量
        self.assertEqual(MOD['slots']('cached_one'),1)
        self.assertEqual(MOD['slots']('loader_dual'),2)
        with self.assertRaises(ValueError):
            MOD['slots']('unknown')

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),28)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
