import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "experiments/02.1-gpu-sustained-performance"
spec = importlib.util.spec_from_file_location("sustained_analysis", path/"scripts/analyze.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class SustainedTests(unittest.TestCase):
    def test_rate_is_total_work_over_total_time(self):
        rows = [dict(n=1000, count=1,ms=ms) for ms in [1,3]]
        self.assertEqual(analysis.rate(rows),1)

    def test_missing_data(self):
        with self.assertRaises(ValueError):
            analysis.summarize([], [dict(t=0)])

    def test_committed_run(self):
        data = path / 'data'
        rows, plots = analysis.summarize(analysis.load(data/'windows.jsonl'),
                                         analysis.load(data/'telemetry.jsonl'))
        self.assertEqual(len(rows),9)
        self.assertEqual(len(plots),9)
        for row in rows:
            self.assertGreater(row['steady'],0)
            self.assertTrue(0 <= row['power_pct'] <= 100)
