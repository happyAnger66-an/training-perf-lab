"""Check the direct Lt controls against independently built training studies."""
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
FIELDS=("train","test","start","ref","norm","clipped","residual_rel","checked")


def checkpoints(n,case,mode):
    path,=(ROOT/"experiments").glob(f"02.{n}-*")
    values={}
    for file in (path/"data").glob("*/run-*.jsonl"):
        for row in map(json.loads,file.read_text().splitlines()):
            if row["case"]!=case or row["round"]!=1 or row["mode"]!=mode:
                continue
            for point in row["checks"]:
                k=row["seed"],point["i"]
                if k in values:
                    raise ValueError(k)
                values[k]=tuple(point[x] for x in FIELDS)
    return values


class DirectControlTests(unittest.TestCase):
    def test_token_transfer(self):
        # Same inputs and paths at 128 tokens, with different randomization.
        for mode in ("addmm","lt","addmm_graph","lt_graph"):
            ref=checkpoints(109,"linear",mode)
            self.assertEqual(len(ref),20)
            self.assertEqual(ref,checkpoints(111,"t128",mode))

    def test_wide_store(self):
        # Compare both store policies against the previous Lt training trajectory.
        for case in ("t128","t512"):
            for suffix in ("","_graph"):
                ref=checkpoints(113,case,"lt"+suffix)
                self.assertEqual(len(ref),12)
                for mode in ("store","consume"):
                    self.assertEqual(ref,checkpoints(115,case,mode+suffix))
