# 02.28 · 最后两个梯度的时间线

复用 [02.26](../02.26-ppu-backward/scripts/backward.cuh) 原有输入生成和双梯度校验，提取 [02.27](../02.27-ppu-gradient-order/scripts/bench.cu) 的调度函数。只测 X 分散的布局。每条记录捕获四次完整执行。内核按输出类型和库布局判断生产 G、计算 dX 或 dW，reduction 归到同流紧邻的上一次 GEMM。

[计划](plan.md) · [追踪逻辑](scripts/trace.py) · [时间线](reports/results.md) · [逐次分解](reports/calls.csv)

在本目录执行 `python3 -B scripts/analyze.py` 和 `python3 -B scripts/plot.py`。依赖 Python 3.10+ 标准库及 02.23、02.27 的分析依赖、02.27 事件表。设备复测保留原 SDK 环境、头文件、02.26 和 02.27 源码与 PyTorch 2.13.0，确认原分配卡 7 空闲，使用新目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
