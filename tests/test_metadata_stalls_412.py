"""验证分块元数据收集开销的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.412-ddp-metadata-stalls'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage412(unittest.TestCase):
    def test_guard(self):
        # 分组必须整除窗口，并与基准使用相同的全均分调度
        for key,value in MOD['CASES'].items():
            if 'chunk' in key:
                self.assertEqual(12%int(key.split('chunk')[1]),0)
            self.assertEqual(value,('rotating','direct'))

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),36)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
