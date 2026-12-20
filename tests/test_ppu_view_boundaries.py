"""Check useful row coverage, address bounds and paired replay equivalence."""
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]/"experiments"


def read(n):
    home,=ROOT.glob(f"02.{n}-*")
    return [x for path in (home/"data").glob("*/run-*.jsonl")
            for x in map(json.loads,path.read_text().splitlines()) if x["round"]==1]


class UsefulRowsTests(unittest.TestCase):
    def test_boundaries(self):
        # Exercise all admissible row counts, including cases where several batches
        # borrow a prefix and where 8*T is just large enough for a single window.
        for p in (513,514,521,545):
            for t in range((p+7)//8,p):
                for j in range(8):
                    start=min(j*t,8*t-p)
                    offset=t*j-start
                    self.assertGreaterEqual(start,0)
                    self.assertLessEqual(start+p,8*t)
                    self.assertEqual(range(start,start+p)[offset:offset+t],range(j*t,(j+1)*t))

    def test_same_512_control(self):
        # Recover the original 512-row measurement without changing numeric data.
        old={(v["seed"],v["case"]):v["checks"] for v in read(143)}
        new={(v["seed"],v["case"][0]+v["case"].split("_")[1]):v["checks"]
             for v in read(145) if v["case"][1:4]=="512"}
        self.assertEqual(len(old),12)
        self.assertEqual(old,new)

    def test_factorial_controls(self):
        # Compare optimizer paths using all ten checkpoints and all four seeds.
        def by_case(n,c):
            return {v["seed"]:v["checks"] for v in read(n) if v["case"]==c}
        for a,c,b,d in ((145,"t512_512",155,"t_full"),(145,"v512_513",155,"v_full"),
                        (153,"v_full",155,"v_full"),(153,"v_norm",155,"v_norm")):
            left=by_case(a,c)
            self.assertEqual(len(left),4)
            self.assertEqual(left,by_case(b,d))
        for c in ("t_full","v_full","t_norm","v_norm"):
            self.assertEqual(by_case(155,c),by_case(159,c))

    def test_two_rows_control(self):
        # With no borrowing, the 513-row dW control repeats 02.147 exactly.
        old={v["seed"]:v["checks"] for v in read(147) if v["case"]=="t513_513"}
        new={v["seed"]:v["checks"] for v in read(161) if v["case"]=="t_full"}
        self.assertEqual(len(new),4)
        self.assertEqual(old,new)
