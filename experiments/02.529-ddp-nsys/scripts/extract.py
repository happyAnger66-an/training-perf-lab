"""Export only labeled local training steps and CUDA durations. All times in ns."""
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import sys


def regions(db):
    items = {}
    for start,end,tid,label in db.execute("""
        SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value) AS label
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
        WHERE coalesce(n.text,s.value) LIKE 'lab|%' """):
        _,rank,rep,mode,step,part = label.split('|')
        key = int(rank),int(rep),mode,int(step)
        row = items.setdefault(key,dict(tid=tid))
        if row['tid']!=tid or part in row or end is None or end<start:
            raise ValueError('ambiguous or incomplete range')
        row[part] = (start,end)
    if len(items)!=8*3*4*12:
        raise ValueError(f'expected all labeled rank-steps, got {len(items)}')
    spans = defaultdict(list)
    for key,r in items.items():
        if not r['bw'][1]<=r['boundary'][0]<=r['boundary'][1]<=r['sgd'][0]:
            raise ValueError('overlapping CPU ranges')
        spans[r['tid']].append((r['sgd'][0],r['sgd'][1],key))
    return items,{tid:sorted(groups) for tid,groups in spans.items()}


def boundaries(db,items):
    """Find the boundary record and first same-thread event record following SGD."""
    api = defaultdict(list)
    for tid,a,cid in db.execute("""
        SELECT r.globalTid,r.start,r.correlationId
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
        WHERE s.value LIKE 'cudaEventRecord%' """):
        api[tid].append((a,cid))
    for rows in api.values():
        rows.sort()
    events = {(pid >> 24,cid):(ts,dev,stream) for pid,cid,ts,dev,stream in db.execute("""
        SELECT globalPid,correlationId,timestamp,deviceId,streamId
        FROM CUPTI_ACTIVITY_KIND_CUDA_EVENT """)}
    result = {}
    for key,r in items.items():
        tid = r['tid']
        records = api[tid]
        j = bisect_right(records,(r['boundary'][0],))
        k = bisect_right(records,(r['sgd'][1],))
        if not (records[j][0] < r['boundary'][1] and j+1==k):
            raise ValueError('missing or ambiguous boundary record')
        result[key] = [events[tid >> 24, records[idx][1]] for idx in (j,k)]
    return result


def extract(db,device_trace):
    items,spans = regions(db)
    anchors = boundaries(db,items) if device_trace else {}
    starts = {tid:[r[0] for r in rows] for tid,rows in spans.items()}
    launches = {}
    for tid,begin,end,cid,api in db.execute("""
        SELECT r.globalTid,r.start,r.end,r.correlationId,s.value
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
        WHERE s.value LIKE 'cudaLaunchKernel%' """):
        if tid not in starts:
            continue
        i = bisect_right(starts[tid],begin)-1
        if i<0 or begin>=spans[tid][i][1]:
            continue
        _,limit,key = spans[tid][i]
        tag = tid >> 24,cid
        if end>limit or tag in launches:
            raise ValueError('ambiguous launch')
        launches[tag] = key,begin,end
    jobs = defaultdict(list)
    streams = defaultdict(set)
    for pid,cid,start,end,device,stream,name in db.execute("""
        SELECT k.globalPid,k.correlationId,k.start,k.end,k.deviceId,k.streamId,s.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName """):
        tag = pid >> 24,cid
        if tag not in launches:
            continue
        key,begin,finish = launches.pop(tag)
        if device!=key[0] or start<begin or end<=start:
            raise ValueError('inconsistent kernel')
        streams[key].add(stream)
        zero = items[key]['bw'][1]
        jobs[key].append([begin-zero,finish-zero,start-zero,end-zero,name])
    if launches:
        raise ValueError(f'{len(launches)} unpaired CUDA launches')
    for key,r in sorted(items.items()):
        rank,rep,mode,step = key
        zero = r['bw'][1]
        kernels = sorted(jobs[key])
        if len(kernels)!=16 or len(streams[key])!=1:
            raise ValueError(f'{key} has {len(kernels)} kernels on {len(streams[key])} streams')
        if any(a[3]>b[2] for a,b in zip(kernels,kernels[1:])):
            raise ValueError('overlapping SGD kernels')
        bounds = []
        if device_trace:
            for ts,dev,stream in anchors[key]:
                if dev!=rank or stream not in streams[key]:
                    raise ValueError('event does not belong to SGD stream')
                bounds.append(ts-zero)
        yield dict(rank=rank,rep=rep,case=mode,step=step,bounds=bounds,sgd_start=r['sgd'][0]-zero,
                   sgd_end=r['sgd'][1]-zero,kernels=kernels)


if __name__=='__main__':
    with sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+'?mode=ro',uri=True) as db:
        for row in extract(db,sys.argv[2]=='on'):
            print(json.dumps(row,separators=(',',':')))
