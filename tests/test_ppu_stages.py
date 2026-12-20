"""Check stage queue safety, units, and exact replay of the 02.10 archive."""
import csv
import tempfile
import unittest
from pathlib import Path
from runpy import run_path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1] / "experiments/02.10-ppu-stages"


class StageTests(unittest.TestCase):
    def test_replay(self):
        # Rebuild every archived timing table from its SHA-verified raw samples.
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            mod = run_path(str(ROOT/"scripts/analyze.py"))
            mod["analyze"](ROOT/"data",out)
            for group in mod["GROUPS"]:
                name = group + ".csv"
                self.assertEqual((out/name).read_bytes(), (ROOT/"reports"/name).read_bytes())
            run_path(str(ROOT/"scripts/plot.py"))["plot"](out, out/"stages.svg")
            ElementTree.parse(out/"stages.svg")
            self.assertEqual((out/"stages.svg").read_bytes(), (ROOT/"figures/stages.svg").read_bytes())

    def test_queue(self):
        # Model the latest allowed completion, including non-power-of-two wrap and drain.
        for depth in range(1,9):
            slots = [None]*depth
            pending = []
            issued = []

            def issue(tile):
                self.assertIsNone(slots[tile % depth])
                self.assertNotIn(tile % depth, [p % depth for p in pending])
                pending.append(tile)
                issued.append(tile)

            def wait(keep):
                while len(pending) > keep:
                    t = pending.pop(0)
                    slots[t % depth] = t

            if depth > 1:
                slots[0] = 0
                issued.append(0)
                for j in range(1,depth-1):
                    issue(j)
            for i in range(256):
                future = i+depth-1
                if future < 256:
                    issue(future)
                if depth == 1:
                    wait(0)
                self.assertEqual(slots[i % depth],i)
                slots[i % depth] = None
                if i+1 < 256 and depth > 1:
                    wait(depth-2 if future < 256 else 0)
            self.assertFalse(pending)
            self.assertEqual(issued, list(range(256)))

    def test_ratios(self):
        # Distinguish the historical kernel control from the new ring<2>.
        for group, depth in [("sweep", 6), ("extend", 8)]:
            with (ROOT/"reports"/f"{group}.csv").open() as f:
                rows = {r["case"]:r for r in csv.DictReader(f)}
            for i in range(1,depth+1):
                r = rows[f"s{i}"]
                self.assertEqual(int(r["declared_B"]),10496*i)
                for col,key in [("vs_bound","bound"),("vs_s2","s2")]:
                    self.assertAlmostEqual(float(r[col]),float(rows[key]["ms"])/float(r["ms"]),places=5)
                self.assertAlmostEqual(float(r["tflops"]),137.438953472/float(r["ms"]),places=3)
