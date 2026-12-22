"""Plot the more conservative of the two CTA-cap vs default speed ratios."""
import csv
from pathlib import Path
import sys

from analyze import BENCH, MODES


def plot(folder):
    with (folder/'candidates.csv').open() as f:
        rows = list(csv.DictReader(f))
    index = {(int(r['nodes']),r['mode'],int(r['repeat']),int(r['MiB'])):r for r in rows}
    if len(index)!=len(rows) or len(index)!=2*3*len(BENCH['CASES']):
        raise ValueError('expected all settings and layouts')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="584" viewBox="0 0 950 584">',
           '<title>AllReduce + GEMM step speed relative to the faster default schedule</title>',
           '<rect width="950" height="584" fill="#f7f9fc"/>',
           '<g font-family="Arial,sans-serif" fill="#172b44" text-anchor="middle">']

    def label(x,y,text,sz=16,attrs=''):
        svg.append(f'<text x="{x}" y="{y}" font-size="{sz}" {attrs}>{text}</text>')

    label(28,36,'AllReduce + GEMM    /    CTA cap vs. default',24,'text-anchor="start" font-weight="700"')
    label(28,63,'BF16   ·   4096 × 4096 × 4096   ·   Each cell shows the lower speed ratio across A and B.',16,'text-anchor="start"')
    label(68,129,'MiB')
    label(163,129,'GEMMs')
    for nodes in (1,2):
        center = 388+(nodes-1)*362
        label(center,101,f'{nodes} × 8 GPUs',18,'font-weight="700"')
        for col,mode in enumerate(MODES[1:]):
            x = center + (col-1)*112
            label(x,129,'Max '+mode[3:])
            for i,(count,mib) in enumerate(BENCH['CASES']):
                y = 162+i*46
                if nodes==1 and col==0:
                    label(68,y+5,mib)
                    label(163,y+5,count)
                row = index[nodes,mode,count,mib]
                ratio = min(float(row[k]) for k in ('speed_A','speed_B'))
                candidate = int(row['candidate'])
                color = '#bcead9' if candidate else '#f9d6c8' if ratio<0.97 else '#e4ebf4'
                svg.append(f'<rect x="{x-53}" y="{y-20}" width="106" height="40" rx="5" fill="{color}"/>')
                label(x,y+6,f'{ratio:.3f}×',16)
    for x,color,caption in [(30,'#bcead9','Passes both checks'),(290,'#e4ebf4','No pass, ratio ≥ 0.97'),(595,'#f9d6c8','Ratio below 0.97')]:
        svg.append(f'<rect x="{x}" y="519" width="19" height="17" rx="3" fill="{color}"/>')
        label(x+29,533,caption,15,'text-anchor="start"')
    label(30,565,'Ratio = faster default step time / capped async time. Values above 1 favor the cap.',15,'text-anchor="start"')
    svg.append('</g></svg>')
    (folder/'overlap.svg').write_text('\n'.join(svg)+'\n')


if __name__=='__main__':
    plot(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'reports')
