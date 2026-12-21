"""验证主机方向轮换的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.426-ddp-balance-host-work'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage426(unittest.TestCase):
    def test_guard(self):
        # 交替方案每个时间点恰有四对向右发，下步反转
        for j in range(2):
            self.assertEqual(sum(MOD['layout'](('alternate','direct'),r,j,True)[0]==0 for r in range(8)),4)
        # 主程序通过 02.422 引入计数器，避免首次记录名称未绑定
        import symtable
        table=symtable.symtable((ROOT/'scripts/bench.py').read_text(),'bench.py','exec')
        self.assertTrue(table.lookup('counter').is_assigned())

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),36)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
