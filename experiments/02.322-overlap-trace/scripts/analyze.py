"""Match only BF16 compute and all-reduce events on the same device."""
from statistics import median
from runpy import run_path
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
B=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))


def devices(r):
    mm,ar=[],[]
    for idx,lane,start,dur in r["events"]:
        name=r["labels"][idx].lower()
        if name.startswith(("gemm_","nvjet_")):
            mm.append((start,start+dur))
        elif "allreduce" in name and ("bf16" in name or "bfloat16" in name):
            ar.append((start,start+dur))
        elif "fillfunctor" not in name and "allreduce" not in name:
            raise ValueError('unknown event')
    n=r["repeat"]
    if len(ar)!=12 or len(mm)!=12*n:
        raise ValueError("unknown kernel sequence")
    results=[]
    for i,(a,b) in enumerate(ar):
        segment=mm[i*n:(i+1)*n]
        shared=sum(max(0,min(b,y)-max(a,x)) for x,y in segment)
        comp=sum(y-x for x,y in segment)
        if shared>min(b-a,comp)+0.01:
            raise ValueError("double-counted interval")
        if i+1<len(ar) and max(b,segment[-1][1])>min(ar[i+1][0],mm[(i+1)*n][0])+0.01:
            raise ValueError('step boundary')
        results.append((b-a,comp,shared))
    return [median(column) for column in zip(*results,strict=True)]


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    summary=[]
    for pl in 'hp':
        for trial in 'AB':
            folder=ROOT/'data'/pl/('18'+trial)
            B['verify_state'](folder,pl,1,8)
            cases={(m,s,mode):[] for m,s in ((1,4),(1,256),(4,256)) for mode in ('serial','async')}
            for rank in range(8):
                seen=set()
                for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines():
                    r=json.loads(line)
                    key=(r["repeat"],r["mib"],r["mode"])
                    if key in seen or r["trial"]!=trial or r["rank"]!=rank or len(r["timings"])!=5:
                        raise ValueError("bad rank trace")
                    cases[key].append(r)
                    seen.add(key)
                if seen!=cases.keys():
                    raise ValueError('incomplete group')
            for (repeat,mib,mode),records in cases.items():
                baseline=median(max(w) for w in zip(*(r["timings"] for r in records),strict=True))
                trace=max(r["trace_us"] for r in records)
                comm,comp,shared=[median(v) for v in zip(*(devices(r) for r in records),strict=True)]
                summary.append(dict(platform=pl,trial=trial,repeat=repeat,MiB=mib,mode=mode,
                                    wall_us=baseline,trace_us=trace,bias_pct=100*(trace/baseline-1),
                                    within5=int(abs(trace/baseline-1)<=0.05),
                                    ar_kernel_us=comm,mm_kernel_us=comp,intersection_us=shared))
    B['write'](dest/'summary.csv',summary)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
