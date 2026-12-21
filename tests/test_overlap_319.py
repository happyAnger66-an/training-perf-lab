"""Check serialized and overlapped latency semantics, gate and all rank data."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]/"experiments/02.319-communication-gemm"
A = run_path(str(ROOT/'scripts/analyze.py'))


class Overlap(unittest.TestCase):
    def test_timeline(self):
        # The given example has a 60 ms ideal and a 75 ms wall time.
        r=A['one']({'mm':40,'ar':60,'serial':100,'async':75})
        self.assertAlmostEqual(r['speed'],4/3)
        self.assertEqual((r['ideal'],r['saved'],r['excess']),(60,25,15))

    def test_gate(self):
        # A median improvement cannot replace directional consistency.
        good=A['one']({'mm':50,'ar':70,'serial':120,'async':90})
        bad=A['one']({'mm':50,'ar':70,'serial':120,'async':140})
        self.assertEqual(A['summarize']([good]*6+[bad]*3)['gate'],0)
        self.assertEqual(A['summarize']([good]*7+[bad]*2)['gate'],1)

    def test_replay(self):
        # Recompute all tables from rank files after verification.
        with TemporaryDirectory() as tmp:
            A['replay'](Path(tmp))
            for name in ('summary.csv','samples.csv','paired.csv'):
                self.assertEqual((Path(tmp)/name).read_bytes(),(ROOT/'reports'/name).read_bytes())
