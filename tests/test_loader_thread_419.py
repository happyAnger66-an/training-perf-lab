"""验证后台锁页生产者的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.419-ppu-loader-thread'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage419(unittest.TestCase):
    def test_guard(self):
        # 每个形状均含同步基准和三个任务深度
        for prefix in ('mixed','heavy'):
            self.assertEqual({key.split('_')[1] for key in MOD['CASES'] if key.startswith(prefix)},
                             {'pin','loader','bg1','bg2','bg4'})

    def test_imports(self):
        # 在无设备的主机上也应能加载计时与后台队列所需的标准库
        source=(ROOT/'scripts/bench.py').read_text().split('import torch')[0]
        symbols={}
        exec(source,symbols)
        self.assertTrue({'timedelta','ThreadPoolExecutor','deque'} <= symbols.keys())

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),20)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
