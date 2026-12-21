"""Show the controlling stage for each loss implementation."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def render():
    with (ROOT.parent/'experiments/02.382-ddp-loss-lifetime/reports/summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    buf=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 454" role="img">',
         '<title>同一损失，整步峰值由最高的阶段决定</title>',
         '<rect width="980" height="454" fill="#f6f9fc"/>',
         '<g fill="#142b46" font-family="sans-serif" font-size="17">',
         '<text x="34" y="42" font-size="25" font-weight="bold">只降低一个阶段，整步能省多少？</text>',
         '<text x="34" y="76">重卡 7168 × 1024 · 额外活跃峰值（MiB）· 深色为每行最高值，按整数比较</text>']
    for i,name in enumerate(['前向与损失','损失反向','末四层反向','整步峰值']):
        buf.append(f'<text x="{335+155*i}" y="118" text-anchor="middle">{name}</text>')
    labels=[('plain_square','手写平方和'),('plain_release','提早释放预测'),('plain_mse','框架 MSE'),
            ('plain_manual','释放 + 残差反向'),('tail_square','后 8 层重算 + 平方和'),('tail_manual','后 8 层重算 + 残差反向')]
    for i,(key,name) in enumerate(labels):
        rs=[r for r in rows if r['case']==key]
        y=133+42*i+13*(i>=4)
        assert len(rs)==4
        buf.append(f'<text x="34" y="{y+24}">{name}</text>')
        for j,col in enumerate(('forward','loss','block4','peak')):
            values=[round(float(r[col])) for r in rs]
            assert len(set(values))==1
            high=values[0]==round(float(rs[0]['peak']))
            bg='#8a401c' if j==3 else '#155c80' if high else '#dfeaf1'
            fg='white' if high else '#142b46'
            x=335+155*j
            buf.append(f'<rect x="{x-73}" y="{y}" width="146" height="36" rx="4" fill="{bg}"/>')
            buf.append(f'<text x="{x}" y="{y+24}" fill="{fg}" text-anchor="middle">{values[0]}</text>')
    buf.extend(['<text x="34" y="433">H200 与 PPU 各两轮取整一致。整步还检查了未展示的其余阶段。</text>','</g></svg>'])
    return '\n'.join(buf)+'\n'


if __name__=='__main__':
    (ROOT/'loss-20261222.svg').write_text(render())
