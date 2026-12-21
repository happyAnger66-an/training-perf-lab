"""验证小批亲和性的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.453-small-host-affinity'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage453(unittest.TestCase):
    def test_guard(self):
        self.assertEqual(len(MOD['LIB']['MODES']),8)
        MOD['LIB']['check'](dict(cpus=[8,88],nodes=1),'h',0)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),32)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
