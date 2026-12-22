"""Exercise 02.522 against archived evidence and in-memory decision cases."""
import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import analyze as lab


class Tests(unittest.TestCase):
    def test_reference(self):
        # Compare all historical cases with the original paired timing summaries.
        with TemporaryDirectory() as temp:
            dest = Path(temp)
            lab.replay(lab.OLD/'data/h', dest, True)
            with (dest/'historical.csv').open() as f:
                rows = list(csv.DictReader(f))
            with (lab.OLD/'reports/summary.csv').open() as f:
                ref = [r for r in csv.DictReader(f) if r['platform']=='h']
            self.assertEqual(len(rows),32)
            for row,old in zip(rows,ref,strict=True):
                self.assertEqual({k:row[k] for k in old if k!='platform'},
                                 {k:v for k,v in old.items() if k!='platform'})
            self.assertFalse((dest/'candidates.csv').exists())

    def test_gates(self):
        # Both rounds must beat the faster of default serial and async.
        ref = [dict(serial=100,concurrent=130),dict(serial=120,concurrent=100)]
        for times, gates, expected in [((95,96),(1,1),1), ((101,96),(1,1),0),
                                       ((95,99),(1,1),0), ((95,96),(1,0),0)]:
            tests = [dict(concurrent=t,gate=g) for t,g in zip(times,gates)]
            row = lab.compare(ref,tests)
            self.assertEqual(row['candidate'],expected)
            self.assertEqual((row['default_A_us'],row['default_B_us']),(100,100))
            self.assertEqual((row['capped_A_us'],row['capped_B_us']),times)
        with self.assertRaises(ValueError):
            lab.compare(ref[:1],tests[:1])

    def test_idle(self):
        # Use the previous allocation's metadata to validate the read-only gates.
        prev = lab.ROOT.parent/'02.521-h200-nccl-paths'
        lab.preflight(prev)
        with TemporaryDirectory() as temp:
            d = Path(temp)
            for p in (prev/'data/28baseA').glob('*-0.*'):
                (d/p.name).write_bytes(p.read_bytes())
            (d/'sdk-0.txt').write_text('2.14.1+cu130 13.0\n')
            lab.check_node(d,0,'base')
            with self.assertRaises(ValueError):
                lab.check_node(d,0,'max4')
            (d/'settings-0.txt').write_text('NCCL_MAX_CTAS=4\nNCCL_SOCKET_IFNAME=eth0\n')
            lab.check_node(d,0,'max4')
            (d/'process-count-0.csv').write_text('before,1\n')
            with self.assertRaises(ValueError):
                lab.check_node(d,0,'max4')

    def test_missing_group(self):
        # Incomplete sweeps cannot emit performance results.
        with TemporaryDirectory() as temp:
            d = Path(temp)
            with self.assertRaises(FileNotFoundError):
                lab.replay(d,d)
            self.assertFalse((d/'candidates.csv').exists())


if __name__=='__main__':
    unittest.main()
