"""Exercise 02.524 aggregate integrity, experiment order and archival comparisons."""
import csv
import math
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

LESSON=Path(__file__).resolve().parents[1]/'experiments/02.524-ddp-wire-precision'
LAB=run_path(str(LESSON/'scripts/analyze.py'))


class TestWire(unittest.TestCase):
    def test_counterbalancing(self):
        # All positions and ordered neighbors occur equally often in C through F.
        orders=[LAB['ORDERS'][t] for t in 'CDEF']
        for col in zip(*orders):
            self.assertEqual(set(col),set('0123'))
        self.assertEqual(len({p for seq in orders for p in zip(seq,seq[1:])}),12)

    def test_slowest_first(self):
        # A different slow rank per window must not be hidden by rank medians.
        times=[{'us':[5,1,5,1,5,1,1]},{'us':[1,5,1,5,1,5,1]}]
        self.assertEqual(LAB['window_time'](times,'us'),5)
        times[0]['us'][1]=math.nan
        with self.assertRaises(ValueError):
            LAB['window_time'](times,'us')

    def test_replay(self):
        # Recompute the CPU and accelerator tables from verified rank files.
        with TemporaryDirectory() as d:
            dest=Path(d)
            LAB['replay'](LESSON/'data/cpu',dest,'cpu')
            for name in ['archive','ratios','timings']:
                report=name+'.csv'
                self.assertEqual((dest/report).read_bytes(),
                                 (LESSON/'reports/cpu'/report).read_bytes())
            with (dest/'timings.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),24)
            for r in rows:
                self.assertEqual(float(r['input_MiB']),4 if r['mode'] in ('native','fp32') else 2)
            with (dest/'archive.csv').open() as f:
                old=list(csv.DictReader(f))
            for lesson in ['02.324','02.326']:
                folder,=LESSON.parent.glob(lesson+'-*')
                with (folder/'reports/summary.csv').open() as f:
                    original=list(csv.DictReader(f))
                actual=[{k:r[k] for k in original[0]} for r in old if r['source']==lesson]
                self.assertEqual(original,actual)
