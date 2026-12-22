"""Check course coverage, Markdown links and reproducible paired-window accounting."""
import csv
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
TREE = run_path(str(ROOT/'scripts/course_tree.py'))
LESSON = ROOT/'experiments/02.523-overlap-budget'


class CourseTreeTest(unittest.TestCase):
    def test_catalog(self):
        # A lesson has one primary home. Additional resource links may cross topics.
        text = (ROOT/'README.md').read_text()
        self.assertEqual(TREE['render'](text), text)
        tree = text.split(TREE['START'])[1].split(TREE['END'])[0]
        rows = [s for s in tree.splitlines() if s.startswith('| [')]
        paths = [r.split('](')[1].split(')')[0] for r in rows if not r.startswith('| [02.486 ')]
        expected = [str(p.relative_to(ROOT)) for p in (ROOT/'experiments').glob('*/README.md')]
        self.assertCountEqual(paths,expected)
        self.assertEqual(len(rows),len(paths)+1)
        self.assertTrue(all(r.count('|')==5 for r in rows))
        self.assertEqual(tree.count('<details>'),tree.count('</details>'))
        self.assertEqual(tree.count('| 课次 |'),sum(map(len,TREE['TREE'].values())))

    def test_links(self):
        # Test relative file targets without fetching external URLs.
        for doc in (ROOT/'README.md', ROOT/'docs/roadmap.md', LESSON/'README.md'):
            for dest in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
                if not dest.startswith(('#','http:','https:')):
                    self.assertTrue((doc.parent/dest.split('#')[0]).exists(),dest)

    def test_training_map(self):
        path = ROOT/'docs/training-map.svg'
        svg = ElementTree.parse(path)
        links = [a.attrib['href'] for a in svg.iter('{http://www.w3.org/2000/svg}a')]
        self.assertTrue(links)
        for href in links:
            self.assertTrue((path.parent/href).is_file(), href)
        roadmap = (path.parent/'roadmap.md').read_text()
        anchors = re.findall(r'\]\(#([^)]+)\)', roadmap)
        anchors += re.findall(r'\]\(docs/roadmap\.md#([^)]+)\)', (ROOT/'README.md').read_text())
        for anchor in anchors:
            self.assertIn('## '+anchor+'\n', roadmap)


class OverlapTest(unittest.TestCase):
    def test_windows(self):
        # Validate each saved-time identity and the paired summary against 02.522.
        with TemporaryDirectory() as folder:
            dest = Path(folder)
            run_path(str(LESSON/'scripts/analyze.py'))['replay'](dest)
            for name in ('windows.csv','summary.csv'):
                self.assertEqual((dest/name).read_bytes(),(LESSON/'reports'/name).read_bytes())
            with (dest/'windows.csv').open() as f:
                windows = list(csv.DictReader(f))
            self.assertEqual(len(windows),288)
            for r in windows:
                self.assertAlmostEqual(float(r['budget_us'])-float(r['extra_us']),
                                       float(r['saved_us']),delta=2e-6)
            with (LESSON.parent/'02.522-h200-overlap-ctas/reports/sweep.csv').open() as f:
                expected = {(r['nodes'],r['trial'],r['repeat'],r['MiB']):
                            (r['saved'],r['speed'],r['wins']) for r in csv.DictReader(f)
                            if r['mode']=='base'}
            with (dest/'summary.csv').open() as f:
                actual = {(r['nodes'],r['trial'],r['gemms'],r['MiB']):
                          (r['median_saved_us'],r['median_speed'],r['wins'])
                          for r in csv.DictReader(f)}
            self.assertEqual(actual,expected)
