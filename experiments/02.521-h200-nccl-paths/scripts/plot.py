"""Generate a standalone SVG with paired AllToAll and ReduceScatter observations."""
import csv
from pathlib import Path
import sys

dest = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'reports'
with (dest/'large.csv').open() as f:
    rows = {(r['group'],r['op']):r for r in csv.DictReader(f)}

out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 970 612" width="970" height="612">',
       '<title>H200 BF16 256 MiB per-rank effective throughput</title>',
       '<rect width="970" height="612" fill="#f8fafc"/>',
       '<g font-family="Arial, sans-serif" font-size="15" fill="#152947">']


def label(x,y,s,style=''):
    out.append(f'<text x="{x}" y="{y}" {style}>{s}</text>')


def line(x,y,x2,y2,color='#d9e1ed',width=1):
    out.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')


label(28,36,'H200  /  BF16  /  256 MiB', 'font-size="23" font-weight="bold"')
label(28,63,'Effective GB/s per GPU    •    Bars use median time across two runs    •    Dots show A and B', 'fill="#45607f"')
for x,op,color in [(185,'all_to_all','#265ad2'),(585,'reduce_scatter','#007c73')]:
    label(x,100,{'all_to_all':'AllToAll','reduce_scatter':'ReduceScatter'}[op],
          f'font-weight="bold" fill="{color}" font-size="18"')
    for tick in range(0,401,100):
        at = x+tick*.72
        line(at,131,at,582)
        label(at,123,str(tick),'text-anchor="middle" fill="#56728d" font-size="13"')
    for i,(name,group) in enumerate([('1 × 8','18base'),('2 × 4','24base'),('2 × 8   default','28base'),
                                     ('1 HCA','28h1'),('2 HCAs','28h2'),('4 HCAs','28h4'),('8 HCAs','28h8'),
                                     ('QP 2','28q2'),('QP 4','28q4'),('QP 8','28q8'),
                                     ('CROSS_NIC 0','28c0'),('CROSS_NIC 1','28c1')]):
        y = 151 + i*35 + (15 if i>=3 else 0)+(12 if i>=7 else 0)+(12 if i>=10 else 0)
        if x==185:
            label(30,y+5,name)
            if i in [3,7,10]:
                line(28,y-24,930,y-24)
        row = rows[group,op]
        v = float(row['GBs'])
        length = v*.72
        out.append(f'<rect x="{x}" y="{y-9}" width="{length:.2f}" height="18" rx="3" fill="{color}" opacity=".78"/>')
        for trial,offset in [('A',-3),('B',3)]:
            pos = x+float(row[trial])*.72
            out.append(f'<circle cx="{pos:.2f}" cy="{y+offset}" r="3" fill="#152947" stroke="white"/>')
        right = x+max(float(row['A']),float(row['B']))*.72
        label(round(right)+9,y+5,f'{v:.2f}','font-size="14"')
label(28,601,'All settings below the first divider use 2 nodes × 8 GPUs. Each row varies one NCCL setting.', 'fill="#45607f" font-size="14"')
out.append('</g></svg>')
(dest/'paths.svg').write_text('\n'.join(out)+'\n')
