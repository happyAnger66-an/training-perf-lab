"""Pair independently built training controls by seed and checkpoint."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("train", "test", "start", "ref", "norm", "clipped", "step", "checked")


def checkpoints(lesson, mode):
    root, = (ROOT / "experiments").glob(f"02.{lesson}-*")
    samples = {}
    for path in (root / "data").glob("*/run-*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["mode"] != mode or row["round"] != 1:
                continue
            for x in row["checks"]:
                key = (row["seed"], x["i"])
                if key in samples:
                    raise ValueError(f"Repeated checkpoint {key} in {path.name}")
                samples[key] = tuple(x[k] for k in FIELDS)
    return samples


class MatchedTrainingControls(unittest.TestCase):
    def test_feedback_matches_across_independent_runs(self):
        # Compare raw JSON, avoiding the precision limit of summary CSVs.
        for baseline, lesson, mode in (
            ("combo", 103, "combo"),
            ("combo", 105, "combo_graph"),
            ("tensor", 105, "tensor_graph"),
            ("combo", 107, "separate_graph"),
        ):
            with self.subTest(lesson=lesson, mode=mode):
                reference = checkpoints(101, baseline)
                other = checkpoints(lesson, mode)
                steps = (1, 8, 32, 128, 255, 256) if lesson == 103 else (8, 32, 128, 256)
                keys = {(s, i) for s in (42, 43, 142, 143) for i in steps}
                self.assertEqual(reference.keys() & other.keys(), keys)
                for key in sorted(keys):
                    self.assertEqual(reference[key], other[key], key)
