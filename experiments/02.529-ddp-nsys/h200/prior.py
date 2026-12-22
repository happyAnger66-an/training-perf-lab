"""Count same-thread CUDA runtime calls after SGD and before end-event submission."""
from bisect import bisect_left
from collections import defaultdict
from statistics import median
from pathlib import Path
import sqlite3
import sys
from runpy import run_path

extract = run_path(str(Path(__file__).resolve().parents[1]/'scripts/extract.py'))


def check(path):
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        calls = defaultdict(list)
        for tid,ts,name,done in db.execute("""SELECT r.globalTid,r.start,s.value,r.end
                FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId"""):
            calls[tid].append((ts,name,done))
        for seq in calls.values():
            seq.sort()
        items = extract['regions'](db)[0]
        calls_by_name = defaultdict(list)
        for key,row in items.items():
            seq = calls[row['tid']]
            pos = bisect_left(seq,(row['sgd'][1],))
            offset = 0
            while not seq[pos+offset][1].startswith('cudaEventRecord'):
                offset += 1
            if key==(0,0,'v25_e001',8) and path.parents[1].name=='onA':
                assert offset==1
                ts,name,done = seq[pos]
                yield 1,'example_before_query',1,(ts-row['sgd'][1])/1000,(ts-row['sgd'][1])/1000
                yield 1,'example_query',1,(done-ts)/1000,(done-ts)/1000
                delay = (seq[pos+offset][0]-done)/1000
                yield 1,'example_after_query',1,delay,delay
            for ts,name,done in seq[pos:pos+offset]:
                calls_by_name[name].append((done-ts)/1000)
        for name,values in sorted(calls_by_name.items()):
            yield len(items),name,len(values),median(values),max(values)


if __name__=='__main__':
    print('run,steps,api,calls,median_us,max_us')
    for name in ('onA','onB','liteA','liteB'):
        for row in check(Path(sys.argv[1])/name/'private/trace.sqlite'):
            print(name,*row,sep=',')
