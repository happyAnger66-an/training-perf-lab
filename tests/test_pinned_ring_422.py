"""验证固定锁页环形池的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.422-ddp-pinned-ring'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage422(unittest.TestCase):
    def test_guard(self):
        # 两槽有十次跨步复用，发送端需 84 MiB
        trace=dict(slots=2,submitted=12,joins=10,buffer_bytes=84*2**20,join_ns=999)
        self.assertEqual(MOD['validate'](trace,'slot2',0),84*2**20)
        trace['joins']=9
        with self.assertRaises(ValueError):
            MOD['validate'](trace,'slot2',0)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),56)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
