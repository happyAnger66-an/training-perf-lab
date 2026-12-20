"""Separate Lt query success, actual execution and numeric verification."""
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments/02.36-ppu-lt-output"
M=run_path(str(ROOT/"scripts/analyze.py"))


class LtTests(unittest.TestCase):
    def test_states(self):
        # Rejected candidates cannot contribute a latency.
        x=dict(query=0,returned=1,attempts=[dict(rank=0,bytes=0,status=15)])
        self.assertEqual(M["outcome"](x),("execution_rejected",None))
        self.assertEqual(M["outcome"](dict(query=0,returned=0,attempts=[])),("no_candidates",None))
        self.assertEqual(M["outcome"](dict(query=15,returned=0,attempts=[])),("query_error",None))
        x["attempts"][0]["us"]=[1.]*7
        with self.assertRaises(AssertionError):
            M["outcome"](x)

    def test_replay(self):
        # The summary must exactly reproduce the raw control results.
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            M["analyze"](ROOT/"data",dest)
            for name in ("summary.csv","attempts.csv"):
                self.assertEqual((dest/name).read_bytes(),(ROOT/"reports"/name).read_bytes())
