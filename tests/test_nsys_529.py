"""Device time conservation, event placement and replay of all four traces."""
import csv
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]/'experiments/02.529-ddp-nsys'
LAB = run_path(str(ROOT/'scripts/analyze.py'))


class Nsys(unittest.TestCase):
    def test_split(self):
        jobs = [[i*10+5,i*10+6,i*10+8,i*10+12,'vectorized_elementwise_kernel']
                for i in range(16)]
        row = dict(kernels=jobs,sgd_start=4,sgd_end=160,bounds=[3,180])
        metrics = LAB['split'](row,.177,True,[1,2,170,175])
        self.assertAlmostEqual(metrics['busy'],.064)
        self.assertAlmostEqual(metrics['pre_api'],.045)
        self.assertAlmostEqual(metrics['other_gap'],.045)
        self.assertAlmostEqual(metrics['outside'],.023)
        self.assertAlmostEqual(metrics['pre_end_api'],.008)
        self.assertAlmostEqual(metrics['entry']+metrics['exit'],metrics['outside'])
        with self.assertRaises(ValueError):
            LAB['split'](row,.177,False,[1,2,170,175])
        row['bounds'] = []
        self.assertIsNone(LAB['split'](row,.177,False,[1,2,170,175])['exit'])
        jobs.pop()
        with self.assertRaises(ValueError):
            LAB['split'](row,.177,False,[1,2,170,175])

    def test_replay(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            LAB['replay'](folder)
            for file in (ROOT/'reports').iterdir():
                self.assertEqual(file.read_bytes(),(folder/file.name).read_bytes(),file.name)
            ElementTree.parse(folder/'timeline.svg')
            with (folder/'summary.csv').open() as f:
                counts = [(r['mode'],int(r['pairs']),int(r['after_backward'])) for r in csv.DictReader(f)]
            self.assertEqual(counts,[('off',528,3),('on',528,1),('lite',528,3)])
