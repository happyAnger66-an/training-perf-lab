# 02.23 · 逐批 dW 为什么推迟上游

[02.22](../02.22-ppu-producer/reports/results.md) 里生产第四批 G 的事件明显推迟。本课用设备时间线区分生产内核、同一库调用内部的间隙和相邻调用之间的间隙。[计划](plan.md) · [结果](reports/results.md) · [逐次拆解](reports/calls.csv) · [两次构建](reports/summary.csv)

`scripts/instrument.py` 从 02.22 的源码中提取原有数据生成、参考校验和双流 launch，保留每次调用后的同步。只替换重复采样循环，生成用于 PyTorch profiler 的共享库入口。每次捕获四次完整执行，只归档设备相对时间、内核名和匿名流号，完整追踪在临时目录自动清理。

在本目录用 Python 3.10+ 标准库复算，保留 02.22 的分析依赖和事件表。

```bash
python3 -B scripts/analyze.py
python3 -B scripts/plot.py
```

设备复测依赖 02.22 同一套环境、头文件、源码及 PyTorch 2.13.0。先确认原分配的 ZW-M890P 7 号卡空闲，保存到独立新目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
