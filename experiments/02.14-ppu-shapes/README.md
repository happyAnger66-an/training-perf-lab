# 02.14 · 固定输出精度，对照矩阵形状与默认库

上节用 4096³ 测到五级通用模板 p5 比 s5 快约 2.5%。本节扩展到 13 个对齐形状，加入 SDK 默认库。两条曲线分别给出自研内核和库的吞吐，底部一行只比较两个自研版本。

![形状与吞吐](figures/shapes.svg)

[实验判据](plan.md) · [完整报告](reports/results.md) · [计时程序](scripts/bench.cu) · [首轮原始记录](data/measure/) · [复验原始记录](data/replicate/)

## 怎样保证三者可比

A、B 是行主序 BF16，C 是行主序 FP32，三者都直接写入同一个 FP32 输出缓冲区。默认库经 PPU SDK 的 cublasGemmEx 兼容接口执行。按列主序看，原有内存分别对应 Aᵀ、Bᵀ、Cᵀ，所以调用参数按 B、A 的顺序传入，计算 Cᵀ = Bᵀ Aᵀ，不做额外的转置或输出类型转换。alpha=1、beta=0。该后端的默认算法只代表此次环境。

对自研内核使用二维网格 (N/128, M/128)，每块 128 线程。K 方向每步 16，五级预填会先访问 4 步，本课 K 从 128 开始。参考实现 reg4 使用 64×64 输出分块。输入为 −1 至 1 的 1/8 倍数，乘积和部分和均为 1/64 倍数，K 不超过 8192，足以在 FP32 中精确表达。逐元素相等适用于这套输入。

## 复算与复测

保留 02.7 和 02.12 的解析器，使用 Python 3.10+ 标准库，在本课目录运行，不关闭断言。

```bash
python3 -B scripts/analyze.py
python3 -B scripts/plot.py
```

复测需保留 02.3、02.5、02.8、02.9、02.10 和 02.12 的源码与环境脚本。确认相同 SDK、空闲 7 号 ZW-M890P 和无并发进程，以下步骤使用新目录，不改动归档。程序会检查每次构建的资源及设备指令，其他编译器若发生差异需重新核实。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
