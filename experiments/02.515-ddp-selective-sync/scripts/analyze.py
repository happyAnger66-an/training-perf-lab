"""Validate per-segment synchronization, update quality and actual byte peaks."""
from pathlib import Path
from runpy import run_path
import csv,json

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.509-ddp-first-sync/scripts/analyze.py'))['LIB']
SHAPES={4:(1024,)*4,8:(512,)*8}


def expected(s,k,steps=12):
    out=[]
    for i in range(steps):
        positions={k-1}
        if s=='E' or (s=='G' and i==0):
            positions=set(range(k))
        if s=='S' and i==0:
            positions.add(0)
        for j in sorted(positions):
            out.extend([[i,j,0,48*2**18,False],[i,j,1,16*2**18,True]])
    return out


def analyze(root,dest,hooked=False,shapes=SHAPES,policies='NZGES',number=515):
    groups={'b25':25,**{f'm{k}{s}':48 for k in shapes for s in policies}}
    pairs=[(f'm{k}{s}',f'm{k}S') for k in shapes for s in policies if s!='S']
    pairs.extend(('b25',g) for g in groups if g!='b25')
    pairs.extend((f'm{min(shapes)}S',f'm{k}S') for k in shapes if k!=min(shapes))

    def split(g):
        lengths=(4096,) if g=='b25' else shapes[int(g[1:-1])]
        if sum(lengths)!=4096 or min(lengths)<=0:
            raise ValueError('bad split')
        return [[sum(lengths[:j]),sum(lengths[:j+1])] for j in range(len(lengths))]

    def check(r):
        g=r['case'].split('_')[0]
        s=g[-1]
        if (r['strategy'],r['view'],r['clear'],r['empty'],r['each'],r['models'],r['storages'],r['diagnostic'])!=(
                s,True,s in '5N',True,s=='E',2,[],None):
            raise ValueError('unexpected synchronization policy')
        if ('events' in r)!=hooked:
            raise ValueError('wrong instrumentation')
        if hooked and r['events']!=([] if s=='5' else expected(s,int(g[1:-1]))):
            raise ValueError('bucket events mismatch')
        # Normalize the legacy each flag after validating the new suffix.
        r['each']=False
        return {}

    LIB['LIB']['LIB']['analyze'](root,dest,number,groups=groups,modes=('e001',),steps=12,
                                 pairs=pairs,extra=check,spans=split)
    records=[]
    for p in 'hp':
        for t in 'AB':
            values={g:[] for g in groups}
            for rank in range(16):
                path=root/'data'/p/('28'+t)/f'rank-{rank:02}.jsonl'
                for r in map(json.loads,path.read_text().splitlines()):
                    g=r['case'].split('_')[0]
                    values[g].append((LIB['PRE']['request'](r),(r['peak']-r['base'])/2**20,
                                      r['rel']*1e6,r['full']*1e6))
            for g,v in values.items():
                if g=='b25':
                    continue
                if len(v)!=112:
                    raise ValueError('incomplete rank matrix')
                k,s=int(g[1:-1]),g[-1]
                requests,peaks,native,full=map(max,zip(*v))
                pred=78+70*max(shapes[k])/1024+64*(s in 'NZ')
                records.append(dict(p=p,trial=t,k=k,policy=s,records=len(v),calls=len(expected(s,k)),
                                    measured=int(hooked),predicted=pred,requested=requests,worst=peaks,
                                    max_native_ppm=native,max_full_ppm=full))
    LIB['WRITE'](dest/'audit.csv',records)


def main(dest):
    analyze(ROOT,dest)


if __name__=='__main__':
    main(ROOT/'reports')
