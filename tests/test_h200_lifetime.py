"""Check ownership intervention, matched schedule and byte-for-byte H200 replay."""
import csv
import gc
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest
import weakref

ROOT = Path(__file__).resolve().parents[1]/'experiments/02.529-ddp-nsys/h200'
BENCH = run_path(str(ROOT/'bench.py'))
LAB = run_path(str(ROOT/'analyze.py'))


class Lifetime(unittest.TestCase):
    def test_blocks(self):
        for trial in 'AB':
            order = BENCH['plan'](trial,5)
            self.assertEqual(len(order),15)
            for i in range(0,15,3):
                self.assertCountEqual(order[i:i+3],LAB['MODES'])

    def test_ownership(self):
        class Loss:
            def detach(self):
                return object()

        for mode in LAB['MODES']:
            probe = BENCH['Probe']([mode],False)
            probe.begin(0)
            loss = Loss()
            ref = weakref.ref(loss)
            probe.save(loss,'lab|0|0|v25_e001|1|')
            probe.leaving()
            del loss
            probe.returned()
            gc.collect()
            self.assertEqual(ref() is not None,mode=='hold')
            probe.release()
            gc.collect()
            self.assertIsNone(ref())
            self.assertEqual(len(probe.rows[0]),5)

    def test_replay(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            LAB['replay'](dest)
            for report in (ROOT/'reports').glob('*.csv'):
                self.assertEqual(report.read_bytes(),(dest/report.name).read_bytes(),report.name)
            with (dest/'off-paired.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r['windows']) for r in rows if r['path']=='v'],[20,20])
            with (dest/'off-summary.csv').open() as f:
                group = {r['mode']:r for r in csv.DictReader(f) if r['path']=='v'}
            self.assertEqual({r['n'] for r in group.values()},{'1760'})
            self.assertLess(float(group['hold']['ret']),float(group['normal']['ret']))
            self.assertGreater(float(group['hold']['drop']),float(group['normal']['drop']))
