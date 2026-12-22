"""Guard local peer mapping, conditional counts and the original two-node control."""
from pathlib import Path
from runpy import run_path
import json
import unittest

ROOT = Path(__file__).resolve().parents[1]/'experiments/02.528-ddp-single-node'
LAB = run_path(str(ROOT/'scripts/analyze.py'))


class SingleNode(unittest.TestCase):
    def test_exchange(self):
        for step in range(12):
            plan = [LAB['schedule'](('fixed','e001'),r,step,False) for r in range(8)]
            for rank,(a,b,k,n,peer,mode) in enumerate(plan):
                self.assertEqual((b-a,k,n,mode),(4096,0,7168,'direct'))
                self.assertNotEqual(peer,rank)
                self.assertEqual((peer//2,plan[peer][4]),(rank//2,rank))
                self.assertEqual({a,plan[peer][0]},{0,4096})
        for rank,cross in ((8,False),(0,True)):
            with self.assertRaises(ValueError):
                LAB['schedule'](('fixed','e001'),rank,0,cross)

    def test_strict_counts(self):
        pairs = [dict(callback=c,backward=1,end=e)
                 for c,e in [(11,-11),(10,-20),(11,-10),(12,0),(0,-8),(-1,-50)]]
        stats = LAB['summarize'](pairs)
        self.assertEqual(stats['reversal_pct'],75.)
        self.assertEqual((stats['early_gt10'],stats['later_gt10']),(3,1))
        self.assertEqual(LAB['summarize'](pairs[-2:])['reversal_pct'],'')

    def test_old_rank_is_not_single_node(self):
        path = LAB['TIMING']['SOURCE']/'data/h/28A/rank-00.jsonl'
        with path.open() as stream:
            r = json.loads(next(stream))
        with self.assertRaisesRegex(ValueError,'wrong window'):
            LAB['HOOK']['LIB']['validate'](r,'h','A',470,0,0,0,r['case'],r['cap'],12,
                True,world=8,cross=False,schedule_fn=LAB['schedule'])

    def test_two_node_reference(self):
        rows = LAB['compare'](None,2)
        summary = rows['summary'][-1]
        self.assertEqual((summary['pairs'],summary['early_callback'],
                          summary['later_end_given_callback']),(2464,587,14))
        self.assertEqual(len(rows['timings']),42)
