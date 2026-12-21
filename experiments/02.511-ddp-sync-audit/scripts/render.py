"""Generate a self-contained schedule chart from the uninstrumented run."""
from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parents[1]


def render():
    with (ROOT.parent/'02.509-ddp-first-sync/reports/budget.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['cut']=='2048']
    ink,muted,blue,teal='#102d48','#425d73','#1b518c','#007465'
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 440" role="img" aria-labelledby="title">',
         '<title id="title">梯度为空时，四种同步策略在十二次更新内的最大分配增量</title>',
         '<rect width="1000" height="440" fill="#f6f9fc"/>',
         '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def label(x,y,value,size=16,color=ink,bold=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{color}" text-anchor="{anchor}">{value}</text>')

    label(26,38,'梯度从空开始，何时同步第一段？',25,ink,700)
    label(26,70,'每卡 2048 + 2048 行，每格为一次反向。深色同步梯度，浅色只在本地累积。',16,muted)
    for x,title in [(26,'策略'),(319,'更新 1'),(445,'更新 2'),(590,'12 步同步次数'),(758,'H200'),(870,'PPU')]:
        label(x,114,title,16,muted,600)
    for i,(s,name) in enumerate([('N','每步置空'),('Z','原地清零'),('G','首步额外同步'),('E','每段同步')]):
        y=132+i*59
        v=[r for r in rows if r['policy']==s]
        assert len(v)==4
        out.append(f'<rect x="18" y="{y}" width="964" height="51" rx="7" fill="{("#e2f3ed" if s=="G" else "#ffffff")}"/>')
        label(28,y+32,s+'   '+name,18,ink,600)
        for j in range(4):
            active=j%2 or s=='E' or (s=='G' and j==0)
            x=300+(j//2)*126+(j%2)*52
            out.append(f'<rect x="{x}" y="{y+8}" width="47" height="35" rx="5" fill="{blue if active else "#dde6ee"}"/>')
            label(x+23,y+31,'同步' if active else '本地',14,'white' if active else ink,500,'middle')
        label(640,y+32,v[0]['sync'],18,ink,600,'middle')
        for p,x in [('h',780),('p',890)]:
            peak=max(float(r['worst']) for r in v if r['p']==p)
            label(x,y+32,f'{peak:.1f}',18,teal if peak<=260 else '#a64c18',700,'middle')
    label(26,393,'右列为最大额外分配（MiB），绿色表示未超过 260 MiB。N 以外的策略都原地清零。',15,muted)
    label(26,419,'数据来自 02.509，双节点 16 卡，两种子各 7 个窗口。同步次数按反向计，不等于通信内核数。',14,muted)
    return '\n'.join(out+['</g></svg>'])+'\n'


if __name__=='__main__':
    (ROOT/'reports').mkdir(exist_ok=True)
    (ROOT/'reports/sync.svg').write_text(render())
