"""Plot observed phase peaks from all four 02.378 trials."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def render():
    with (ROOT.parent/'experiments/02.378-ddp-checkpoint-phases/reports/summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    buf=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 950 420" role="img">',
         '<title>两种重算位置的峰值都出现在反向至更新阶段</title>',
         '<rect width="950" height="420" fill="#f7fafc"/>',
         '<g fill="#142b46" font-family="sans-serif" font-size="17">',
         '<text x="32" y="42" font-size="25" font-weight="bold">前向省下的显存，能保留到反向吗？</text>',
         '<text x="32" y="76">最重卡 7168 行 · 16 层残差 MLP · 每段 4 层 · 额外活跃峰值（MiB）</text>']
    for i,(key,name) in enumerate([('buffer','无重算'),('head8','输入端 8 层'),('tail8','输出端 8 层'),('head16','全部 16 层')]):
        y=105+67*i
        buf.append(f'<text x="32" y="{y+29}">{name}</text>')
        for j,(field,color) in enumerate([('forward','#2778ad'),('backward','#b84a20')]):
            values=[round(float(r[field])) for r in rows if r['case']=='fixed_'+key]
            assert len(values)==4 and len(set(values))==1
            v=values[0]
            yy=y+25*j
            buf.append(f'<rect x="176" y="{yy}" width="{v}" height="19" fill="{color}" rx="3"/>')
            buf.append(f'<text x="{186+v}" y="{yy+16}">{v}</text>')
    buf.extend(['<text x="32" y="394" fill="#2778ad">蓝色 • 前向至损失</text>',
                '<text x="240" y="394" fill="#b84a20">橙色 • 反向至更新</text>',
                '<text x="475" y="394">两平台各两轮，取整一致。两阶段峰值不可相加。</text>',
                '</g></svg>'])
    return '\n'.join(buf)+'\n'


if __name__=='__main__':
    (ROOT/'phases-20261222.svg').write_text(render())
