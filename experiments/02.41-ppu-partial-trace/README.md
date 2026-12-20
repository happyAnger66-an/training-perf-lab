# 02.41 · 对照多槽梯度的 FP32 与 BF16 后处理

[计划](plan.md) · [追踪入口](scripts/trace.cu) · [脱敏脚本](scripts/trace.py) · [逐段结果](reports/results.md)

在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库及 02.32 分析依赖和 02.39 和 02.40 的结果。设备复测依赖 02.39 的 SDK 与头文件和 PyTorch 2.13.0。先确认原分配的 ZW-M890P 卡 7 空闲，再独立构建。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```

复算完成后运行 `python3 -B scripts/plot.py`，用汇总表重建[逐段对照图](reports/stages.svg)。
