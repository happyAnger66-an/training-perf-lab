"""验证同步窗口的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.410-ddp-metadata-replay'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage410(unittest.TestCase):
    def test_guard(self):
        # 每个计划覆盖一次同相和错峰的四种来源
        self.assertEqual(len(MOD['CASES']),8)
        self.assertEqual(MOD['DYN']['layout'](('aligned','budget'),0,2,True)[1],4352)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),32)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
