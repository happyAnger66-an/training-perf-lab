import runpy
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]/'experiments/02.3-cuda-gemm'
module = runpy.run_path(str(root/'scripts/analyze.py'))


def sample():
    yield dict(kind='device')
    yield dict(kind='check',m=128,n=192,k=64,elements=128*192)
    for n,batch in [(1024,32),(2048,8),(4096,4)]:
        yield dict(kind='check',m=n,n=n,k=n,elements=n*n)
        for i,name in enumerate(module['NAMES']):
            for r in range(1,6):
                yield dict(kind='timing',m=n,n=n,k=n,kernel=name,round=r,
                           batch=batch,us=[100/(i+1)]*10+[500])


class TestGemm(unittest.TestCase):
    def test_ratios(self):
        table = module['summarize'](sample())
        self.assertEqual(len(table),15)
        self.assertAlmostEqual(table[0]['tflops'],2*1024**3/1e8)
        self.assertEqual(table[4]['speedup'],5)
        self.assertEqual(table[0]['cublas_pct'],20)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            module['summarize'](list(sample())[:-1])

    def test_invalid(self):
        rows = list(sample())
        rows[-1]['us'][0] = float('nan')
        with self.assertRaises(ValueError):
            module['summarize'](rows)

    def test_archived_runs(self):
        import json
        import hashlib
        import csv
        for name in ('run1','run2'):
            data=root/'data'/name
            for line in (data/'SHA256SUMS').read_text().splitlines():
                digest, filename=line.split()
                self.assertEqual(hashlib.sha256((data/filename).read_bytes()).hexdigest(),digest)
            rows=module['summarize'](map(json.loads,(data/'raw.jsonl').read_text().splitlines()))
            archived=list(csv.DictReader((data/'summary.csv').read_text().splitlines()))
            self.assertEqual(len(archived),15)
            for row,saved in zip(rows,archived):
                self.assertEqual(row['version'],saved['version'])
                self.assertAlmostEqual(row['tflops'],float(saved['tflops']))
