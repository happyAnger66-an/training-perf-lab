"""验证排空后延迟暴露比例的测量契约和归档可复算性。"""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.353-ddp-stream-fence'
MOD=run_path(str(ROOT/'scripts/analyze.py'))


class TestStage353(unittest.TestCase):
    def test_guard(self):
        self.assertEqual(MOD['exposure'](0,0),'')
        self.assertAlmostEqual(MOD['exposure'](-1,10),-.1)
        self.assertAlmostEqual(MOD['exposure'](12,10),1.2)

    def test_replay(self):
        # 复算完整配置矩阵并对照已提交的 CSV
        with tempfile.TemporaryDirectory() as d:
            MOD['main'](Path(d))
            with (Path(d)/'summary.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),168)
            for f in Path(d).glob('*.csv'):
                self.assertEqual(f.read_bytes(),(ROOT/'reports'/f.name).read_bytes())
