# 02.19 · 少发三个加法内核，时间去了哪里？

[02.18](../02.18-ppu-dw/reports/results.md) 四个微批各做一次权重梯度计算，使用 beta=1 后，代码里少了三次显式相加，时延却没有明显缩短。本节把同样的 GEMM 与向量加法拆开追踪，再逐一核对完整路径中的设备事件。

![四个微批的累加时间分解](figures/trace.svg)

[计划](plan.md) · [手动调用与计时区别](reports/results.md) · [库调用源码](../02.18-ppu-dw/scripts/dw.cuh) · [追踪包装](scripts/trace.cu) · [完整事件表](reports/events.csv)

## 如何复核

使用 Python 3.10+ 标准库在本课目录执行。保留 02.7、02.17 和 02.18 的解析器与默认断言。

```bash
python3 -B scripts/analyze.py
python3 -B scripts/plot.py
```

在 02.5 的 PPU SDK 环境、原 7 号卡独占空闲且有 PyTorch Profiler 时，采集到新目录。C++ 编译依赖 02.3、02.17 和 02.18。只保留设备事件、相对起始时间和网格等统计字段，主机追踪在临时上下文退出时清理。若更换设备、库版本或算法导致执行序列改变，先查看新记录再更新对应假设。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
