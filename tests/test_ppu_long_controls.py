"""Match shared raw training controls, including pre-schedule and holdout records."""
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]


def read(n,case,mode):
    root,=(ROOT/"experiments").glob(f"02.{n}-*")
    return {(v["seed"],x["i"]):tuple(x[k] for k in
            ("train","test","start","norm","clipped","ref","exact","delta"))
            for path in (root/"data").glob("*/run-*.jsonl")
            for v in map(json.loads,path.read_text().splitlines())
            if v["mode"]==mode and v["case"]==case for x in v.get("checks",[])}


class LongControlTests(unittest.TestCase):
    def test_controls(self):
        # The larger data pool, explicit ranks and padding share specific baseline cases.
        for mode in ("lt","separate"):
            for n,c in ((117,"t1024"),(125,"t512")):
                reference=read(121,c,mode)
                self.assertEqual(len(reference),40)
                self.assertEqual(reference,read(n,c,mode))
        for c in ("t512","t1024"):
            ref=read(117,c,"lt")
            self.assertEqual(len(ref),40)
            self.assertEqual(ref,read(119,c,"rank0"))
            self.assertEqual(ref,read(119,c,"rank1"))
