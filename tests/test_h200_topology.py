"""Check 02.314 snapshot replay, physical link counts and failure cases."""
import io
import json
from pathlib import Path
from runpy import run_path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "experiments/02.314-h200-topology"
analyze = run_path(str(ROOT / "scripts/analyze.py"))


class TopologyTests(unittest.TestCase):
    def setUp(self):
        self.node = json.loads((ROOT / "data/master.json").read_text())

    def test_replay(self):
        # Count each bidirectional GPU pair once and use decimal bytes per second.
        buf = io.StringIO()
        analyze["main"](ROOT / "data", buf)
        self.assertEqual(buf.getvalue(), (ROOT / "reports/summary.csv").read_text())
        for row in analyze["rows"](ROOT / "data"):
            self.assertEqual((row["nv18_pairs"], row["active_ports"], row["rated_GB_s"]), (28, 8, 200))

    def test_down(self):
        # A down port contributes nothing even if sysfs still shows a nominal rate.
        self.node["ports"][0]["state"] = "2: DOWN"
        self.assertEqual(analyze["summarize"](self.node)["rated_GB_s"], 175)

    def test_asymmetry(self):
        # Reject a matrix missing the reciprocal edge.
        self.node["gpus"][0]["links"]["GPU1"] = "PHB"
        with self.assertRaises(ValueError):
            analyze["summarize"](self.node)

    def test_duplicate_neighbor(self):
        # Two GPUs cannot claim the same PIX port in the paired layout.
        self.node["gpus"][0]["links"].update(NIC0="PHB", NIC1="PIX")
        with self.assertRaises(ValueError):
            analyze["summarize"](self.node)
