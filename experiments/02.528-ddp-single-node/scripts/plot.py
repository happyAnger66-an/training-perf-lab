"""Show the conditional count and one single-node example, with explicit time origins."""
import csv
from pathlib import Path
import sys


def plot(folder):
    with (folder/'summary.csv').open() as f:
        totals = [row for row in csv.DictReader(f) if row['trial']=='AB']
    with (folder/'events.csv').open() as f:
        flips = sorted((r for r in csv.DictReader(f) if r['nodes']=='1' and
                        float(r['callback'])>0>float(r['end'])),key=lambda r:float(r['end']))
    scale = max(5,int(max(float(r['reversal_pct'] or 0) for r in totals))+1)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="575" viewBox="0 0 980 575">',
           '<title>回调提前，更新结束却更晚的条件占比</title>',
           '<rect width="980" height="575" rx="16" fill="#f4f7fb"/>',
           '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" fill="#142f4f" font-size="16">']

    def label(x,y,value,style=''):
        out.append(f'<text x="{x}" y="{y}" {style}>{value}</text>')

    def rect(x,y,w,h,color):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="4"/>')

    bold = 'font-weight="bold"'
    mid = 'text-anchor="middle"'
    label(34,43,'三桶回调更早时，有多少次更新反而更晚结束？','font-size="24" '+bold)
    label(34,77,'H200  ·  28 + 28 + 8 MiB 对比单桶 64 MiB  ·  仅统计三桶最后回调提前的配对')
    for i,row in enumerate(totals):
        y = 112+i*50
        label(34,y+18,'单机 8 卡' if row['nodes']=='1' else '双机 16 卡',bold)
        rect(166,y,475,24,'#dee7f1')
        if row['reversal_pct']:
            pct = float(row['reversal_pct'])
            rect(166,y,475*pct/scale,24,'#2264b2' if i==0 else '#6182a3')
            result = f"{row['later_end_given_callback']} / {row['early_callback']}   =   {pct:.2f}%"
        else:
            result = '无符合条件的配对'
        label(678,y+19,result,'font-size="19" '+bold)
    for n in range(6):
        label(166+95*n,212,f'{n*scale/5:g}%',mid+' font-size="14"')
    rect(27,238,926,313,'#ffffff')
    if flips:
        r = flips[len(flips)//2]
        label(51,276,'单机案例  /  三桶相对单桶的时间优势','font-size="21" '+bold)
        label(51,306,f"按更新落后时长排序取中间样本  ·  {r['trial']} 轮  ·  块 {r['rep']}  ·  rank {r['rank']}  ·  第 {r['step']} 步")
        rect(86,406,811,2,'#becddf')
        label(65,412,'0')
        factor = 54/max(abs(float(r[k])) for k in ('callback','backward','end'))
        for j,(k,title) in enumerate([('callback','最后回调'),('backward','反向结束标记'),('end','更新结束标记')]):
            v = float(r[k])
            x = 219+j*270
            h = abs(v)*factor
            color = '#008072' if v>0 else '#bc541d'
            rect(x-68,407-h if v>0 else 407,136,h,color)
            label(x,395-h if v>0 else 431+h,('领先' if v>0 else '落后')+f' {abs(v):.1f} μs',
                  mid+f' fill="{color}" '+bold)
            label(x,515,title,mid+' '+bold)
    out.append('</g></svg>')
    (folder/'comparison.svg').write_text('\n'.join(out)+'\n')


if __name__=='__main__':
    plot(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'reports')
