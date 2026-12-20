"""Verify common controls across 02.125 through 02.144 from raw records."""
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments"


def records(n,kind):
    folder,=ROOT.glob(f"02.{n}-*")
    for f in (folder/"data").glob("*/"+kind+".jsonl"):
        yield from map(json.loads,f.read_text().splitlines())


def points(n,case):
    return {(x["seed"],y["i"]):{k:v for k,v in y.items()
                                 if not k.startswith("dx_") and k!="weight_gap"}
            for x in records(n,"run-*") if x["case"]==case and x["mode"]=="lt"
            for y in x.get("checks",[])}


class PackedControls(unittest.TestCase):
    def test_unpadded(self):
        # All nine unpadded controls reproduce the original Lt training sequence.
        ref=points(125,"t512")
        self.assertEqual(len(ref),40)
        for n in range(127,144,2):
            self.assertEqual(points(n,"t512"),ref)

    def test_input_gradient(self):
        # Adding dX and then rotating its addresses must not affect the optimizer.
        for c in ("h544","v544","h576","v576"):
            self.assertEqual(points(137,c),points(139,c))
        for c in ("h513","v513"):
            self.assertEqual(points(141,c),points(143,c))

    def test_grids(self):
        # Extract actual GEMM dimensions from both independent traces.
        for n in range(128,145,2):
            for x in records(n,"events"):
                c=x["case"]
                grids=[g for name,g,_ in x["labels"] if "dtypeBF16" in name]
                self.assertEqual(len(grids),3 if n>=140 else 2)
                t=int(c[1:])
                self.assertEqual(grids[0],[8,2,4] if t==512 else
                                 [(t+31)//32 if t<=576 else t//64,4,1])
                self.assertEqual(grids[1],[8,4,2] if c[0] in "thav" else [8,8,3])
                if n>=140:
                    self.assertEqual(grids[2],[16,4,1])
