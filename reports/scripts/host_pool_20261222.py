"""Draw only verified cross-platform matches, using allocator.csv as source."""
from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'reports/host-pool-20261222.svg'


def load(n,case):
    src=next((ROOT/'experiments').glob(f'02.{n}-*/reports/allocator.csv'))
    with src.open() as f:
        data=[r for r in csv.DictReader(f) if r['case']==case]
    assert len(data)==4 and {(r['platform'],r['trial']) for r in data}==set(zip('hhpp','ABAB'))
    values={float(r['clean_max']) for r in data}
    assert len(values)==1
    return values.pop()


def render():
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 504" role="img">',
           '<title>锁页工作区布局和单行边界实验</title>',
           '<rect width="920" height="504" fill="#f7fafc"/>',
           '<g font-family="sans-serif" fill="#132f47" font-size="16">']
    def label(x,y,title,style=''):
        parts.append(f'<text x="{x}" y="{y}" {style}>{title}</text>')
    label(36,43,'相同的输入，怎样放进锁页内存？','font-size="25" font-weight="bold"')
    label(36,77,'每进程最高活跃增量（MiB） · H200 与 PPU 各两轮结果一致')
    for m in (0,32,64,96,128):
        x=236+4.4*m
        parts.append(f'<path d="M{x} 120V420" stroke="#ccd7e0" stroke-dasharray="4 4"/>')
        label(x,110,m,'text-anchor="middle"')
    for i,(n,key,title) in enumerate([
            (442,'alternate_plain','等容量双槽'),
            (442,'alternate_parity','按奇偶分别分配'),
            (442,'alternate_ends','输入和标签各自双端'),
            (442,'alternate_packed','合并为单一数组'),
            (445,'below_packed','单一数组 · 10922 行'),
            (445,'above_packed','单一数组 · 10923 行')]):
        y=129+i*45+(25 if i>3 else 0)
        val=load(n,key)
        fill='#215da4' if i<4 else '#b84b21'
        label(36,y+19,title)
        parts.append(f'<rect x="236" y="{y}" width="{val*4.4}" height="25" rx="3" fill="{fill}"/>')
        label(247+val*4.4,y+19,f'{val:g}','font-weight="bold"')
    label(36,451,'蓝色为 7168 行和 1024 行交替。橙色为相邻两批合计行数，每行 6 KiB。')
    label(36,480,'仅计起点等于公共参考量的窗口，已扣除 192 MiB。进程实际峰值还需检查上个窗口留下的分配。','font-size="14"')
    return '\n'.join(parts+['</g></svg>',''])


if __name__=='__main__':
    DEST.write_text(render())
