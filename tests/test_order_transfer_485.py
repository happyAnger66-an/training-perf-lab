"""验证顺序与频率的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.485-ddp-order-transfer'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage485(unittest.TestCase):
    def test_guard(self):
        # 仅末段归约下顺序省 2，每段归约省 1，交互差 1
        d=MOD['compare'](10,8,13,12)
        self.assertEqual((d['delay'],d['order'],d['interaction']),(3.5,1.5,1))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),12)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
