"""验证请求峰值的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.497-ddp-peak-requests'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage497(unittest.TestCase):
    def test_guard(self):
        # 峰值不能低于当前分配
        lib=MOD['LIB']
        v={k+s:1 for k in lib['COUNTERS'] for s in ('_current','_peak')}
        v['allocated_bytes_peak']=0
        with self.assertRaises(ValueError):
            lib['validate'](v)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),104)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
