"""Compare largest-segment and gradient-aware memory models on separate sweeps."""
import csv
from pathlib import Path
from runpy import run_path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
write=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))['write']


def read(n,filename):
    root,=ROOT.parent.glob(f'02.{n}-*')
    with (root/'reports'/filename).open() as f:
        return list(csv.DictReader(f))


def model(cut,s,offset=78,slope=70):
    if not 0<cut<4096 or s not in 'NZ':
        raise ValueError('invalid segment')
    first=offset+slope*cut/1024
    second=offset+slope*(4096-cut)/1024
    return max(first,second),max(first,second+64*(s=='N'))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    ref=read(487,'summary.csv')
    def rounded(case):
        peaks=[round(float(r['peak_mib'])) for r in ref if r['case']==case+'_e001']
        if len(peaks)!=4 or len(set(peaks))!=1:
            raise ValueError('inconsistent calibration')
        return peaks[0]
    slope=(rounded('b48')-rounded('a48'))/2
    offset=rounded('a48')-2*slope
    if (offset,slope)!=(78,70):
        raise ValueError('unrecognized calibration')
    data=[]
    summary=[]
    for n in (491,492):
        rows=read(n,'prediction.csv')
        if len(rows)!=(56 if n==491 else 64):
            raise ValueError('incomplete sweep')
        for r in rows:
            naive,pred=model(int(r['cut']),r['policy'],offset,slope)
            if abs(float(r['predicted'])-pred)>1e-5:
                raise ValueError('changed prediction')
            data.append(dict(source=n,**r,naive=naive,naive_error=float(r['observed'])-naive))
        for s in ('NZ' if n==491 else 'N'):
            for k in ('naive_error','error'):
                err=[float(r[k]) for r in data if r['source']==n and r['policy']==s]
                summary.append(dict(source=n,policy=s,method='largest' if k.startswith('naive') else 'aware',
                                    count=len(err),mae=mean(map(abs,err)),worst=max(map(abs,err)),
                                    under=max(0,max(err)),under_one=sum(x>1 for x in err)))
    write(dest/'summary.csv',summary)
    write(dest/'paired.csv',data)


if __name__=='__main__':
    main(ROOT/'reports')
