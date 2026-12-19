from pathlib import Path
import runpy
import unittest
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[1]/'experiments/02.2-ncu'
analysis = runpy.run_path(str(root/'scripts/analyze.py'))


class KernelProfileTests(unittest.TestCase):
    def test_dispatch(self):
        rows = analysis['collect'](root/'data')
        self.assertEqual([r['m'] for r in rows if r['reduce_us']], [1,8,32])
        self.assertEqual({r['resident_warp_upper_pct'] for r in rows}, {18.75})
        self.assertAlmostEqual(rows[2]['reduce_pct'],19.507,places=2)
        svg = analysis['render'](rows)
        ET.fromstring(svg)
        self.assertEqual(svg,(root/'figures/dispatch.svg').read_text())
