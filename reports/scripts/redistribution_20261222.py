"""Two-seed speed ratios by initial heavy-rank row count."""
from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parents[1]
SIZES=[4224,4352,4480,4608,5120,6144,7168,7680]


def render():
    buf=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 508" role="img">',
         '<title>跨机均分在重卡触发重算后更有价值</title>',
         '<rect width="1080" height="508" fill="#f7fafc"/>',
         '<g fill="#162e45" font-size="17" font-family="sans-serif">',
         '<text x="34" y="42" font-size="25" font-weight="bold">按行重平衡的收益随初始分片变化</text>',
         '<text x="34" y="77">速度比 = 本地自选重算耗时 ÷ 真正搬运后均分耗时　·　双机 16 卡，预算为 360 MiB 活跃增量</text>']
    data=[]
    for folder in ['02.402-ddp-imbalance-sweep','02.403-ddp-cross-sweep']:
        with (ROOT.parent/'experiments'/folder/'reports/paired.csv').open() as f:
            data.append({(r['platform'],int(r['case'].split('_')[0])):r for r in csv.DictReader(f)})
    for j,(platform,label) in enumerate([('h','H200'),('p','PPU')]):
        x=68+520*j
        buf.append(f'<text x="{x}" y="122" font-size="21" font-weight="bold">{label}</text>')
        buf.append(f'<rect x="{x+114}" y="142" width="344" height="248" fill="#e6f0ed"/>')
        for tick in (0.8,1,1.2,1.4,1.6,1.8):
            y=390-244*(tick-.8)
            stroke='#476377' if tick==1 else '#c7d5dd'
            buf.append(f'<path d="M{x} {y}h458" stroke="{stroke}"/>')
            buf.append(f'<text x="{x-8}" y="{y+5}" text-anchor="end" font-size="14">{tick:.1f}×</text>')
        for i,n in enumerate(SIZES):
            col=x+i*57+28
            buf.append(f'<text x="{col}" y="413" text-anchor="middle" font-size="14">{n}</text>')
            for k,color in enumerate(('#1f60a0','#b54a14')):
                r=data[k][platform,n]
                a,b=[390-244*(float(r['speed_'+t])-.8) for t in 'AB']
                cx=col+16*k-8
                buf.append(f'<path d="M{cx} {a}V{b}" stroke="{color}" stroke-width="2"/>')
                for cy in [a,b]:
                    buf.append(f'<circle cx="{cx}" cy="{cy}" r="4" fill="{color}"/>')
    buf.extend(['<text x="35" y="457" fill="#1f60a0">蓝色 · 节点内</text>',
                '<text x="185" y="457" fill="#b54a14">橙色 · 跨节点</text>',
                '<text x="355" y="457">竖线连接两次独立采集值，浅绿区域为本地开始重算的测试点。</text>',
                '<text x="35" y="489">横轴为重卡原始行数，按测试点等距排列。大于 1 表示包含传输的整步更快。</text>',
                '</g></svg>'])
    return '\n'.join(buf)+'\n'


if __name__=='__main__':
    (ROOT/'redistribution-20261222.svg').write_text(render())
