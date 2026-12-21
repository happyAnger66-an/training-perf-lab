"""Dimension-matched comparisons, plus held-out interpolation in latency space."""
import csv
from pathlib import Path
from statistics import median
from runpy import run_path
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / '02.316-multinode'
A = run_path(str(BASE / "scripts/analyze.py"))


def analyze(dest):
    dest.mkdir(parents=True,exist_ok=True)
    values = {}
    with (BASE/'reports/summary.csv').open() as f:
        for r in csv.DictReader(f):
            if r['nodes']!='2':
                continue
            key = (int(r['local']), r['op'],float(r['MiB']))
            values.setdefault(key, {}).setdefault(r['platform'],[]).append(float(r['us']))
    compare, fits = [], []
    for (local,op,s),group in sorted(values.items()):
        h,p = (median(group[k]) for k in 'hp')
        compare.append(dict(local=local,op=op,MiB=s,h_trials=len(group['h']),p_trials=len(group['p']),
                            h_us=h,p_us=p,h_over_p=p/h,h_alg=s*2**20/(1000*h),p_alg=s*2**20/(1000*p)))
        if s!=16:
            continue
        for platform,actual in [('h',h),('p',p)]:
            for low, high in [(4,64),(1,256)]:
                t1,t2=(median(values[local,op,v][platform]) for v in (low,high))
                slope=(t2-t1)/(high-low)
                intercept=t1-slope*low
                pred=intercept+16*slope
                fits.append(dict(platform=platform,local=local,op=op,low=low,high=high,actual=actual,
                                 predicted=pred,error_pct=100*(pred/actual-1),alpha_us=intercept,
                                 effective_GBs=2**20/(1000*slope) if slope>0 else ''))
    if len(fits)!=64 or len(compare)!=112:
        raise ValueError("Incomplete matched sweep")
    A['write'](dest/'matched.csv', compare)
    A['write'](dest/'holdout.csv', fits)
    errors = []
    for platform in 'hp':
        for lo in [4,1]:
            subset=[abs(r['error_pct']) for r in fits if r['platform']==platform and r['low']==lo]
            errors.append(dict(platform=platform,low=lo,med_abs_pct=median(subset),max_abs_pct=max(subset),
                               within10=sum(v<=10 for v in subset),count=len(subset)))
    A['write'](dest/'errors.csv',errors)
    render(dest,compare)


def render(dest,compare):
    import math
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="990" height="465" viewBox="0 0 990 465" font-family="sans-serif">',
         '<rect width="990" height="465" fill="#f7f9fc"/>']
    def label(x,y,s,size=16,color="#192f48",anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{s}</text>')
    label(35,44,"Two nodes · BF16 · 256 MiB per rank",26)
    label(35,75,"H200 / ZW-M890P throughput    |    teal: H200 faster    ·    rust: PPU faster",16)
    for j,n in enumerate((1,2,4,8)):
        label(323+180*j,119,f"2 × {n} GPUs",17,anchor="middle")
    for i,op in enumerate(A['OPS']):
        y=133+64*i
        label(36,y+37,op,18)
        for j,n in enumerate((1,2,4,8)):
            row,=[r for r in compare if r['local']==n and r['op']==op and r['MiB']==256]
            x=238+180*j
            ratio=row['h_over_p']
            opacity=0.13+min(abs(math.log2(ratio))*0.32,0.8)
            fill="#06736c" if ratio>=1 else "#a13f23"
            svg.append(f'<rect x="{x}" y="{y}" width="170" height="56" rx="5" fill="{fill}" opacity="{opacity}"/>')
            label(x+85,y+36,f"{ratio:.2f}×",21,"white" if opacity>0.57 else "#15263f","middle")
    label(35,422,"Two trials per platform. Ratios use median time per platform.",15)
    svg.append('</svg>')
    (dest/'ratio.svg').write_text('\n'.join(svg)+'\n')


if __name__=="__main__":
    analyze(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
