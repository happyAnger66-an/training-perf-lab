"""验证分窗口主机内存计数的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.423-ddp-host-memory-peaks'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage423(unittest.TestCase):
    def test_guard(self):
        # 未重置不能将累计峰值归到单个窗口
        self.assertEqual(MOD['diff']({'reset':False}),-1)
        tr=dict(reset=True,before={'active_bytes.current':2**20},
                allocator={'active_bytes.peak':4*2**20,'active_bytes.current':2**20})
        self.assertEqual(MOD['diff'](tr),3)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),56)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
