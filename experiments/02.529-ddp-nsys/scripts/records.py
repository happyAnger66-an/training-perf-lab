"""Locate CPU cudaEventRecord calls for the two update boundaries."""
import json
from pathlib import Path
import sqlite3
import sys
from bisect import bisect_left
from collections import defaultdict
from extract import regions


def records(db):
    calls = defaultdict(list)
    for tid,a,b in db.execute("""
        SELECT r.globalTid,r.start,r.end
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
        WHERE s.value LIKE 'cudaEventRecord%' """):
        calls[tid].append((a,b))
    for rows in calls.values():
        rows.sort()
    for key,r in sorted(regions(db)[0].items()):
        seq = calls[r['tid']]
        idx = bisect_left(seq,(r['boundary'][0],))
        a,b = seq[idx]
        c,d = seq[idx+1]
        if not (a<=b<=r['boundary'][1] and r['sgd'][1]<=c<=d):
            raise ValueError('ambiguous CPU event markers')
        yield [*key,*(v-r['bw'][1] for v in (a,b,c,d))]


if __name__=='__main__':
    with sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+'?mode=ro',uri=True) as db:
        for row in records(db):
            print(json.dumps(row,separators=(',',':')))
