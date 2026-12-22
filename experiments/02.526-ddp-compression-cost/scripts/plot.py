"""Visualize paired speed ratios, without stacking independent phases."""
import csv
from pathlib import Path
import sys


def plot(folder):
    with (folder/'summary.csv').open() as f:
        ratios = {(int(r['MiB']),r['metric']):r for r in csv.DictReader(f)}
    labels = [('wire','AllReduce','BF16 / FP32'),
              ('buffer_hook','Complete hook','reuse / dynamic BF16'),
              ('buffer_step','Training step','reuse / dynamic BF16'),
              ('dynamic_native','Training step','dynamic BF16 / native'),
              ('reuse_native','Training step','reuse BF16 / native')]
    marks = [16,64,256]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="510" viewBox="0 0 920 510">',
           '<title>H200 2 x 8 GPUs, gradient compression cost</title>',
           '<rect width="920" height="510" fill="#f7f9fc"/>',
           '<g font-family="Arial, sans-serif" fill="#18334f" font-size="15">']

    def text(x,y,s,style=''):
        out.append(f'<text x="{x}" y="{y}" {style}>{s}</text>')

    text(28,38,'H200   /   2 × 8 GPUs   /   BF16 gradient compression','font-size="23" font-weight="bold"')
    text(28,68,'Paired speed ratio   ·   above 1.0 favors the first path   ·   FP32 gradient size per GPU')
    for j,size in enumerate(marks):
        text(331+222*j,112,f'{size} MiB','font-size="18" font-weight="bold" text-anchor="middle"')
    for i,(name,label,detail) in enumerate(labels):
        y = 127+i*65
        text(28,y+23,label,'font-weight="bold"')
        text(28,y+44,detail,'style="fill:#4d647d" font-size="14"')
        for j,size in enumerate(marks):
            r = ratios[size,name]
            v = float(r['speed'])
            x = 225+j*222
            bg,fg = ('#d5efe8','#006350') if v>1 else ('#ffe6d5','#973905')
            out.append(f'<rect x="{x}" y="{y}" width="212" height="59" rx="6" fill="{bg}"/>')
            text(x+106,y+26,f'{v:.3f}×',f'text-anchor="middle" style="fill:{fg}" font-weight="bold" font-size="20"')
            text(x+106,y+47,f"{r['wins']}/6 wins",'text-anchor="middle" font-size="14"')
    text(28,485,'Median of six paired runs   ·   3 buckets per step   ·   2,048 rows per GPU   ·   MLP width varies by column')
    out.append('</g></svg>')
    (folder/'ratios.svg').write_text('\n'.join(out)+'\n')


if __name__=='__main__':
    plot(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'reports')
