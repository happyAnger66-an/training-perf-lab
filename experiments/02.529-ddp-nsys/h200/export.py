"""Join CPU range samples, GPU events and launches. Export no process identifiers."""
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from extract import regions,extract
from records import records


def inside(seq,start,end):
    return seq[bisect_left(seq,(start,)):bisect_left(seq,(end,))]


def export(db):
    core = regions(db)[0]
    threads = {r['tid'] for r in core.values()}
    ranges = {}
    for a,b,tid,label in db.execute("""
            SELECT start,end,globalTid,text FROM NVTX_EVENTS WHERE text LIKE 'life|%' """):
        _,rank,rep,case,step,part = label.split('|')
        key = int(rank),int(rep),case,int(step)
        frame = ranges.setdefault(key,{})
        if core[key]['tid']!=tid or part in frame or a>=b:
            raise ValueError('invalid CPU range')
        frame[part] = (a,b)
    samples,switches = defaultdict(list),defaultdict(list)
    for stamp,tid,cid in db.execute('SELECT start,globalTid,id FROM COMPOSITE_EVENTS ORDER BY start'):
        if tid in threads:
            samples[tid].append((stamp,cid))
    for stamp,tid in db.execute('SELECT start,globalTid FROM SCHED_EVENTS WHERE isSchedIn=0 ORDER BY start'):
        if tid in threads:
            switches[tid].append((stamp,))
    if threads-set(samples) or threads-set(switches):
        raise ValueError('missing main thread samples or switches')
    graph,tensor = set(),set()
    for cid,name in db.execute("""
        SELECT c.id,s.value FROM SAMPLING_CALLCHAINS c JOIN StringIds s ON s.id=c.symbol
        WHERE s.value LIKE '%autograd::Node::~Node(%' OR s.value LIKE 'THPVariable_dealloc(%' """):
        (tensor if name.startswith('THPVariable_dealloc(') else graph).add(cid)
    for row,calls in zip(extract(db,True),records(db),strict=True):
        key = row['rank'],row['rep'],row['case'],row['step']
        if key!=tuple(calls[:4]):
            raise ValueError('record mismatch')
        r = core[key]
        tid = r['tid']
        zero = r['bw'][1]
        last = row['kernels'][-1][3]+zero
        a,b = ranges[key]['return']
        if not r['sgd'][1]<=a<b<=calls[6]+zero<=calls[7]+zero<=ranges[key]['drop'][0]:
            raise ValueError('misplaced CPU range')
        host = dict(ret_exposed=max(0,b-max(last,a))/1000)
        for part in ('return','drop'):
            left,right = ranges[key][part]
            ids = [cid for _,cid in inside(samples[tid],left,right)]
            host[part+'_samples'] = len(ids)
            host[part+'_graph'] = sum(cid in graph for cid in ids)
            host[part+'_tensor'] = sum(cid in tensor for cid in ids)
            host[part+'_switches'] = len(inside(switches[tid],left,right))
        yield dict(**row,records=calls[4:],host=host)


if __name__=='__main__':
    with sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+'?mode=ro',uri=True) as db:
        for r in export(db):
            print(json.dumps(r,separators=(',',':')))
