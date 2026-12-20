# 02.25 · 提前搬的 X 是否在最后一批 G 前就绪

复用 [02.24](../02.24-ppu-direct/reports/results.md) 的数据准备、全量校验和双流调用。通过 [02.23](../02.23-ppu-overlap/README.md) 同样的追踪方式，按流提取设备内拷贝和计算内核的相对时间。只保留匿名化设备记录。

[计划](plan.md) · [追踪代码](scripts/trace.py) · [结果](reports/results.md) · [逐次数据](reports/calls.csv)

在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库，保留 02.23 与 02.24 的分析依赖。设备复测需要 02.24 源码、对应的头文件与 SDK 环境、PyTorch 2.13.0。先核对原分配卡 7 空闲，使用新目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
