"""Reproduce the cost breakdown and audit scheduling and numerical controls."""
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]/'experiments/02.526-ddp-compression-cost'
LAB = run_path(str(ROOT/'scripts/analyze.py'))
SPEC = LAB['SPEC']


class CompressionCost(unittest.TestCase):
    def test_balance(self):
        orders = [SPEC['order'](t) for t in SPEC['TRIALS']]
        self.assertEqual(len({widths for widths,_,_ in orders}),6)
        for column in zip(*(m for _,m,_ in orders)):
            self.assertCountEqual(column,SPEC['MODES'])
        for width in (512,1024,2048):
            self.assertEqual(sum(SPEC['sizes'](width)),16*width**2*4)

    def test_window(self):
        rows = [{'step':{'m':[2,10,3]}},{'step':{'m':[8,4,2]}}]
        self.assertEqual(LAB['window'](rows,'step','m'),8)

    def test_reject_invalid(self):
        line = (ROOT/'data/A/rank-00.jsonl').read_text().splitlines()[0]
        for field, name, bad in [('step','native',[1]*6),('cache_bytes','reuse',0),
                                 ('equal','reuse',1),('update_pct','dynamic',float('nan'))]:
            r = json.loads(line)
            r[field][name] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                LAB['validate'](r,'A',0,512,r['torch'])

    def test_summary(self):
        rows = [dict(MiB=n,trial=t,max_update_pct=0,**dict.fromkeys(LAB['PAIRS'],v))
                for n in (16,64,256) for t,v in zip('ABCDEF',[0.9,1.01,1.04,1.06,1.07,1.09])]
        _,ratios = LAB['summarize'](rows)
        for r in ratios:
            self.assertAlmostEqual(r['speed'],1.05)
            self.assertEqual(r['wins'],5)
            self.assertEqual(r['candidate'],1 if r['metric'].endswith('_native') else '')
        with self.assertRaises(ValueError):
            LAB['summarize'](rows[1:])

    def test_replay(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            LAB['replay'](ROOT/'data',dest)
            run_path(str(ROOT/'scripts/plot.py'))['plot'](dest)
            for p in (ROOT/'reports').iterdir():
                self.assertEqual(p.read_bytes(),(dest/p.name).read_bytes())
