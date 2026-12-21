"""Validate the multinode sweep, checksums and slowest-rank window protocol."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]/"experiments/02.316-multinode"
A = run_path(str(ROOT/"scripts/analyze.py"))


class MultinodeTests(unittest.TestCase):
    def test_aggregation(self):
        # Preserve changes of slow rank within the 15 synchronized windows.
        self.assertEqual(A['aggregate']([list(range(1,16)),list(range(15,0,-1))]), (12,15,15))
        with self.assertRaises(ValueError):
            A['aggregate']([[1]*14])

    def test_replay(self):
        # Check all complete groups against immutable local measurements.
        with TemporaryDirectory() as tmp:
            A['replay'](ROOT/'data', Path(tmp))
            for name in ('large.csv','summary.csv'):
                self.assertEqual((ROOT/'reports'/name).read_bytes(),(Path(tmp)/name).read_bytes())
