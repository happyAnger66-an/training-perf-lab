"""验证长窗口生产约束的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.428-ppu-credit-horizon'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage428(unittest.TestCase):
    def test_guard(self):
        # 长窗口中两份额度需要等待 34 次，原始长度不可复用
        t=dict(fetch=[1]*36,submit=[2]*36,tail=1000,work=1000,calls=36,
               cap=2,joins=34,submitted=36,reset=True,
               allocator={'active_bytes.peak':2**20},before={'active_bytes.current':0})
        row=dict(trace=t,total=10,case='heavy_cap2')
        self.assertEqual(MOD['stats'](row)['extra'],1)
        t['joins']=10
        with self.assertRaises(ValueError):
            MOD['stats'](row)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),10)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
