"""Validate clean H200 DDP groups, paired weak scaling and complete replay."""
import csv
from pathlib import Path
from runpy import run_path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.525-ddp-scale'
LAB=run_path(str(ROOT/'scripts/analyze.py'))


class TestScale(unittest.TestCase):
    def test_rank_count(self):
        # Reject incomplete groups even if all the files actually present have valid hashes.
        folder=ROOT/'data/n2/A'
        for n in (1,4,8,16):
            with self.subTest(n=n),self.assertRaises((FileNotFoundError,ValueError)):
                LAB['BENCH']['trial'](folder,'A','h',n)

    def test_reference(self):
        # When both layouts take the same step time, fixed work per GPU scales perfectly.
        groups={}
        for n in (1,2):
            for t in LAB['TRIALS']:
                groups[n,t]={'fp16':dict(wire_us=1,hook_us=2,step_us=100,rows_s=n*8*2048*1e4,
                    wire_speed=1.5,hook_speed=1.2,vs_native=1.04,vs_fp32=1.1,
                    grad_pct=0.2,update_pct=0.02,zero_pct=0.1,worst_us=130)}
        r=LAB['compare'](2,'fp16',groups)
        self.assertEqual((r['weak_eff_pct'],r['AB_candidate']),(100,1))
        groups[2,'A']['fp16']['vs_fp32']=1.02
        self.assertEqual(LAB['compare'](2,'fp16',groups)['AB_candidate'],0)

    def test_replay(self):
        # Both layouts from the same allocation must be complete, with real wire samples only on custom hooks.
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            LAB['replay'](ROOT/'data',dest)
            for f in ('topology.csv','trials.csv','summary.csv'):
                self.assertEqual((ROOT/'reports'/f).read_bytes(),(dest/f).read_bytes())
            with (dest/'trials.csv').open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),48)
            for r in rows:
                self.assertEqual(int(r['world']),int(r['nodes'])*8)
                self.assertEqual(float(r['input_MiB']),64 if r['mode'] in ('native','fp32') else 32)
                self.assertEqual(r['wire_us']=='',r['mode']=='native')
