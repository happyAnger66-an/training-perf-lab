"""Draw the entire local timeline of the sixth steady iteration, without averaging timestamps."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]


def plot(dest):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 550" font-family="sans-serif">',
         '<rect width="1080" height="550" fill="#f8fafc"/>']
    def label(x,y,text,size=16,color="#132f49"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{text}</text>')
    label(36,43,"H200   ·   BF16 AllReduce 256 MiB + 4096³ GEMM",26)
    label(36,74,"Node-local 8 ranks    /    A, rank 0, step 6    /    one measured stream pair    /    common scale",16)
    for i in range(5):
        pos=230+i*166
        svg.append(f'<path d="M{pos} 122 V478" stroke="#d2deea"/>')
        label(pos-5,112,str(400*i))
    label(975,112,"μs")
    source=[json.loads(line) for line in (ROOT/'data/h/18A/rank-00.jsonl').read_text().splitlines()]
    for j,(n,mode) in enumerate(((1,'serial'),(1,'async'),(4,'serial'),(4,'async'))):
        row,=[r for r in source if (r['repeat'],r['mib'],r['mode'])==(n,256,mode)]
        ar=[e for e in row['events'] if 'bf16' in row['labels'][e[0]] and 'AllReduce' in row['labels'][e[0]]][5]
        gemms=[e for e in row['events'] if row['labels'][e[0]].startswith('nvjet_')][5*n:6*n]
        base=min(ar[2],gemms[0][2])
        y=145+j*88
        label(36,y+20,f"{n} GEMM · {mode}",18)
        label(36,y+43,f"{max(e[2]+e[3] for e in [ar]+gemms)-base:.1f} μs",15,"#435c74")
        for k,(_,_,start,duration) in enumerate([ar]+gemms):
            x=230+0.415*(start-base)
            fill='#de792c' if k==0 else '#1455a0'
            svg.append(f'<rect x="{x:.2f}" y="{y+25*min(k,1)}" width="{0.415*duration:.2f}" height="21" fill="{fill}" rx="3" stroke="white"/>')
    label(36,514,"AllReduce",17,"#b65512")
    label(153,514,"GEMM",17,"#1455a0")
    label(250,514,"Local kernel span only. Use untraced wall times for speedup.",15)
    svg.append('</svg>')
    dest.write_text(chr(10).join(svg)+chr(10))


if __name__=='__main__':
    plot(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports/timeline.svg')
