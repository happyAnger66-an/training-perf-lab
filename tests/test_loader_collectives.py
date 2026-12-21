"""Recompute all loader and gradient-overlap summaries without PyTorch or a GPU."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["02.311-loader", "02.312-gradient-overlap", "02.313-loader-allreduce"]


def module(i):
    return run_path(str(ROOT/"experiments"/NAMES[i]/"scripts/analyze.py"))


class PipelineChecks(unittest.TestCase):
    def test_replay(self):
        # Recalculate every table, including SHA-256 and rank pairing checks.
        for i, lesson in enumerate(NAMES):
            with self.subTest(lesson=lesson), TemporaryDirectory() as tmp:
                module(i)["main"](Path(tmp))
                reports = ROOT/"experiments"/lesson/"reports"
                expected = {p.name: p.read_bytes() for p in reports.glob("*.csv")}
                self.assertTrue(expected)
                self.assertEqual(expected, {p.name: p.read_bytes() for p in Path(tmp).glob("*.csv")})

    def test_gate(self):
        # Both seeds must clear a strict throughput threshold and four paired wins.
        for i in range(3):
            gate = module(i)["gate"]
            self.assertTrue(gate([(1.04, 4), (1.05, 5)]))
            self.assertFalse(gate([(1.03, 4), (1.05, 5)]))
            self.assertFalse(gate([(1.04, 3), (1.05, 5)]))

    def test_copy_lifetime(self):
        # Premature slot overwrites must fail even when all arrivals precede the reads.
        marks = [[2*i, 2*i+1, 2*i+1, 2*i+3] for i in range(96)]
        spans = module(0)["spans"]
        self.assertAlmostEqual(spans(marks)[2], 95/96)
        marks[2][0] = 2.5
        with self.assertRaises(AssertionError):
            spans(marks)

    def test_trace_filter(self):
        # A disrupted trace still describes execution order but supplies no timings.
        events = [[0, 0, 3*i, 2.] for i in range(64)]
        events += [[1, 1, 3*i+2, 1.] for i in range(64)]
        trace = module(1)["trace"]
        row = dict(mode="flat", labels=["mm", "pcclAllReduce"], events=events)
        self.assertEqual(trace(row, 3.)["overlap_us"], 0.)
        self.assertEqual(trace(row, 2.)["overlap_us"], "")

    def test_three_way(self):
        # Pairwise intersections can exist with no simultaneous three-way overlap.
        events = [["compute", 0, 4*i, 3.] for i in range(64)]
        events += [["upload", 1, 4*i, 1.] for i in range(8)]
        events.append(["reduce", 2, 1, 1.])
        hits = module(2)["concurrent"]
        self.assertEqual(hits(events)["triple_hit"], 0)
        events[-1][2] = .5
        self.assertEqual(hits(events)["triple_hit"], 1)

    def test_timeline(self):
        # Render the same step and source intervals as the archived plot.
        path = ROOT/"experiments"/NAMES[1]
        self.assertEqual(run_path(str(path/"scripts/plot.py"))["plot"](),
                         (path/"reports/timeline.svg").read_text())
