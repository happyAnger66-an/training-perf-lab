"""验证同步反向事件的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.481-ddp-last-backward'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage481(unittest.TestCase):
    def test_guard(self):
        # 钩子前缀不应改变大小段顺序
        MOD['LIB']['check'](dict(case='vs48',rows=4096,spans=[[1024,4096],[0,1024]]))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),56)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
