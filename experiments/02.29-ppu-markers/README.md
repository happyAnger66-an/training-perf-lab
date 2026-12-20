# 02.29 · 同一次执行的事件与内核时标

[02.28](../02.28-ppu-gradient-trace/reports/results.md) 观察到首个 dX 内核结束时刻和另一次实验的事件时间有差距。本课在同一组调用上同时采两种数据，排除跨实验相减的歧义。

[计划](plan.md) · [回调与追踪](scripts/trace.py) · [对照结论](reports/results.md) · [逐次配对](reports/calls.csv)

每条原始记录按追踪前、追踪中、追踪后三段保存，每段八次调用。每个事件向量从起始事件计时，依次为 G1、G4、首个 dX、全部 dX、dW。追踪仅保留核与拷贝的匿名设备时间，单位 μs。事件与内核按同一次调用配对，前后段仅作为扰动对照。

在本目录用 Python 3.10+ 标准库执行 `python3 -B scripts/analyze.py`，需保留 02.28 的分析依赖。复测使用 02.26、02.27 的源码及匹配环境和 PyTorch 2.13.0。确认原分配卡 7 空闲，另建目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
