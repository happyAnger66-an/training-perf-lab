"""Reproduce DDP weak and strong scaling, same-data hashes and training checks."""
from pathlib import Path
from runpy import run_path
import sys
from statistics import mean, median
import json
import math

ROOT=Path(__file__).resolve().parents[1]
A=run_path(str(ROOT.parent/'02.320-ddp-buckets/scripts/analyze.py'))
B=A['BASE']


def scaling(t0, t, world, regime):
    if regime not in ("strong","weak"):
        raise ValueError(regime)
    ratio=world/8
    speed=t0/t*(ratio if regime=="weak" else 1)
    return speed, speed/ratio


def process(pl,cfg,t):
    nodes,cards=map(int,cfg)
    world=nodes*cards
    folder=ROOT/'data'/pl/(cfg+t)
    B['verify_state'](folder,pl,nodes,cards)
    groups={(n,c):[] for n in {16384,world*2048} for c in (25,64)}
    for rank in range(world):
        seen=set()
        for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines():
            r=json.loads(line)
            key=r['total'],r['cap']
            if ((r['rank'],r['trial'],r['world'],r['seed'])!=(rank,t,world,51 if t=='A' else 151)
                    or r['batch']*world!=r['total'] or key in seen or not 0<r['norm']<float('inf')):
                raise ValueError('rank or case mismatch')
            if r['buckets']!=([28<<20,28<<20,8<<20] if key[1]==25 else [64<<20]):
                raise ValueError('unexpected bucket layout')
            if (not math.isfinite(r['initial']) or not 0<r['final']<r['initial'] or
                    len(r['us'])!=7 or any(not math.isfinite(x) or x<=0 for x in r['us'])):
                raise ValueError('invalid training window')
            groups[key].append(r)
            seen.add(key)
        if seen!=groups.keys():
            raise ValueError('incomplete')
    for (n,c),records in sorted(groups.items()):
        hashes={r['sha'] for r in records}
        if len(hashes)!=1:
            raise ValueError("shards differ")
        times=[max(s) for s in zip(*(r['us'] for r in records),strict=True)]
        yield dict(platform=pl,cfg=cfg,trial=t,world=world,cap=c,total=n,local=n//world,
                   sha=hashes.pop(),initial=mean(r['initial'] for r in records),
                   final=mean(r['final'] for r in records),step_us=median(times),
                   rows_per_sec=n*1e6/median(times))


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    raw,results=[],[]
    for pl in 'hp':
        configs=['18','24','28']+(['48'] if pl=='p' else [])
        for t in 'AB':
            cases={}
            hashes={}
            for cfg in configs:
                for r in process(pl,cfg,t):
                    cases[cfg,r['total'],r['cap']]=r
                    if hashes.setdefault(r['total'],r['sha'])!=r['sha']:
                        raise ValueError('data mismatch')
                    raw.append(r)
            for cfg in configs:
                world=int(cfg[0])*int(cfg[1])
                for regime,n in [('strong',16384),('weak',world*2048)]:
                    for c in (25,64):
                        current=cases[cfg,n,c]
                        baseline=cases['18',16384,c]
                        gap=abs(current['final']/baseline['final']-1) if regime=='strong' else None
                        if gap is not None and gap>0.001:
                            raise ValueError("end loss gap")
                        speed,eff=scaling(baseline['step_us'],current['step_us'],world,regime)
                        results.append(dict(platform=pl,cfg=cfg,trial=t,regime=regime,cap=c,
                                            local=n//world,step_us=current['step_us'],speed=speed,eff=eff,
                                            vs25=cases[cfg,n,25]['step_us']/current['step_us'],
                                            loss_gap='' if gap is None else f'{gap:.5e}'))
    B['write'](dest/'raw.csv',raw)
    B['write'](dest/'scaling.csv',results)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
