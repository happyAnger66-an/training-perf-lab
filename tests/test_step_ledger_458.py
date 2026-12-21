"""验证设备事件分解的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.458-ddp-step-ledger'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage458(unittest.TestCase):
    def test_guard(self):
        g={k:list(range(1,13)) for k in ('ready','open','start','forward','backward','end')}
        self.assertEqual(sum(x['gap'] for x in MOD['partition'](g)),12)
        g['open'][2]=0
        with self.assertRaises(ValueError):
            list(MOD['partition'](g))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),44)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
