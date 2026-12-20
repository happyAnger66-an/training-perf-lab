# 02.15 · 相同 FLOP 数，不同输出长宽

沿用 [02.14 计时程序](../02.14-ppu-shapes/scripts/bench.cu) 和相同的两个设备函数。输出块数为 B=(M/128)×(N/128)，每块计算 2×128×128×K FLOP。固定 K=4096 和 B，改变矩阵长宽，计算量和输出字节数保持相同。交换 M、N 的镜像形状还保持 A、B 输入字节总量不变。

[实验计划](plan.md) · [形状列表](scripts/grid.cuh) · [完整结果](reports/results.md) · [首轮原始数据](data/measure/) · [复验记录](data/replicate/)

## 复算

使用 Python 3.10+ 标准库，保留断言。在此目录执行。脚本还会核对两个内核的指令和资源是否与 02.14 的归档一致。

```bash
python3 -B scripts/analyze.py
```

在相同 SDK 与硬件、7 号卡空闲且无竞争任务时复测，保留 02.14 的所有依赖。结果另存新目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
