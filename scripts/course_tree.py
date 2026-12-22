"""Rebuild the collapsible course tree, preserving hand-written resource links."""
from collections import Counter
from pathlib import Path
import argparse
import re

ROOT = Path(__file__).resolve().parents[1]
START, END = '<!-- courses:start -->', '<!-- courses:end -->'
# -1 is 01, 0 is 02. Other integers are suffixes, never decimal fractions.
TREE = {
    '性能建模与硬件基线': {
        '从 GEMM 到 Roofline': '-1 0 1 2',
        'PPU 建模与跨硬件对照': '4 5',
    },
    'GPU 内核与访存优化': {
        '手写 GEMM、分块、共享内存与流水线': '3 6-10',
        '驻留、指令、网格与形状': '11-17',
        '权重梯度、打包与数据到达顺序': '18-25',
        '反向传播、提交顺序与舍入': '26-36',
        '部分和、合并与并发': '37-44',
        '张量表、共享输入与批量 GEMM': '53-68',
    },
    '梯度裁剪与优化器': {
        '范数、广播与全局裁剪': '45-52',
        '裁剪精度、向量化与就地更新': '69-80',
        '视图、分散写回与融合裁剪': '81-90',
        'AdamW 权重、数值漂移与训练步': '91-100',
        'AdamW 查表与对照实验': '209-216',
        '分布式优化器、状态分片与数值反馈': '328-333',
    },
    '单卡训练与计算图': {
        '训练步基线、图重放与矩阵乘实现': '101-116',
        '精度反馈、学习率、填充与打包': '117-134',
        '张量视图、布局与反向边界': '135-152',
        '权重梯度尾行与迁移边界': '153-170',
        '展开、配对、预取与变长周期': '171-188',
        '图切分、事件、复制与盈亏平衡': '189-208',
        '双层网络与长尾形状': '217-234',
        'ReLU、掩码与临时空间': '235-248',
    },
    '收敛、长跑与训练启动开销': {
        '学习率变化、训练时长与停止判据': '249-268',
        '多组输入、图副本与数据暂存': '269-282',
        '首次启动与重放开销': '283-298',
        '异步执行与主机提交': '299-310',
    },
    '集合通信与计算重叠': {
        '拓扑、带宽模型与 AllReduce 算法': '314-318',
        '空闲复测、RoCE 与 NCCL 网卡调优': '520-521',
        '通信与 GEMM 重叠、CTA 限制与净收益': '312 319 322 522-523',
        '多机启动与端口检查': '486',
    },
    'DataLoader、锁页内存与传输': {
        'CPU 准备、存储、复制流与预取': '311 313 334-345',
        '慢卡、周期性延迟与队列供给': '346-363',
        '输入流水线、异步搬运与锁页复用': '413-424',
        '主机预算、打包、预取与负载分配': '425-440',
        '变长批次、锁页池与 CPU 亲和性': '441-457',
        '首批、补货顺序与逐卡归因': '458-467',
    },
    'DDP、梯度同步与微批': {
        '分桶、扩展、梯度累积与压缩': '320-321 323-327 524-526',
        '不等长微批、归一化、合并与裁剪': '364-374',
        '通信桶流水线、事件与尾部等待': '468-479 527-529',
        '反向顺序、桶选择与跨形状复验': '480-485',
        '首次同步、选择性同步与更新校验': '508-519',
    },
    '显存、检查点与动态负载': {
        '激活重计算、反向峰值与损失函数': '375-387',
        '分配器、权重和激活显存': '388-399',
        '节点内外负载重分配与元数据': '400-412',
        '微批切分、梯度生命周期与峰值': '487-500',
        '分配请求、迁移与留出验证': '501-507',
    },
}


def numbers(spec):
    for token in spec.split():
        if '-' in token[1:]:
            lo, hi = map(int, token.split('-'))
            yield from range(lo, hi+1)
        else:
            yield int(token)


def code(i):
    return {-1:'01', 0:'02'}.get(i, f'02.{i}')


def new_row(i, folder):
    prefix = folder.relative_to(ROOT).as_posix()
    title = (folder/'README.md').read_text().splitlines()[0].lstrip('# ')
    title = re.sub(r'^'+re.escape(code(i))+r'\s*[·｜、—-]?\s*', '', title)
    title = title.replace('|','｜')
    raw = f'[采样]({prefix}/data/)' if (folder/'data').is_dir() else '见课内来源'
    dest = next((name for name in ('reports/results.md','reports/summary.csv','reports/')
                 if (folder/name).exists()), 'README.md')
    return (f'| [{code(i)} {title}]({prefix}/README.md) | [脚本]({prefix}/scripts/) '
            f'| {raw} | [结果]({prefix}/{dest}) |')


def render(text):
    begin, block = text.split(START)
    block, end = block.split(END)
    indexed = {}
    for row in block.splitlines():
        m = re.match(r'^\| \[(0[12](?:\.\d+)?) ', row)
        if m:
            key = m[1]
            if key in indexed:
                raise ValueError('duplicate lesson '+key)
            indexed[key] = row
    folders = {p.parent.name.split('-')[0]:p.parent
               for p in (ROOT/'experiments').glob('*/README.md')}
    ids = [code(i) for topics in TREE.values() for spec in topics.values() for i in numbers(spec)]
    expected = set(folders) | {'02.486'}  # Port regression in 02.316
    if Counter(ids)!=Counter(expected) or set(indexed)-expected:
        raise ValueError(f'check TREE: {Counter(ids)-Counter(expected)}, '
                         f'{expected-set(ids)}, stale rows {set(indexed)-expected}')
    count = sum(map(len,TREE.values()))
    lines = [START,'', f'共 **{len(TREE)} 个主题 · {count} 个分支 · {len(ids)} 个课次**。展开主题，再展开分支，按课号查代码、采样和结果。','']
    for num,(category,topics) in enumerate(TREE.items(),1):
        size = sum(len(list(numbers(s))) for s in topics.values())
        lines.extend(['<details>',f'<summary><strong>{num:02}　{category}</strong>　·　{size} 课</summary>',''])
        for name,spec in topics.items():
            group = list(numbers(spec))
            labels = []
            for token in spec.split():
                seq = list(numbers(token))
                labels.append(code(seq[0]) if len(seq)==1 else code(seq[0])+'–'+code(seq[-1]))
            lines.extend(['<details>',f'<summary>{name}　·　{"、".join(labels)}</summary>','',
                          '| 课次 | 测量代码 | 原始采样 | 结果 |','|---|---|---|---|'])
            for i in group:
                key = code(i)
                row = indexed[key] if key in indexed else new_row(i,folders[key])
                if i!=486 and f'](experiments/{folders[key].name}/README.md)' not in row:
                    raise ValueError('unexpected lesson path '+key)
                lines.append(row)
            lines.extend(['','</details>',''])
        lines.extend(['</details>',''])
    return begin+'\n'.join(lines)+END+end


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    path = ROOT/'README.md'
    old = path.read_text()
    tree = render(old)
    if parser.parse_args().check:
        if old!=tree:
            raise SystemExit('run python3 scripts/course_tree.py')
    else:
        path.write_text(tree)
