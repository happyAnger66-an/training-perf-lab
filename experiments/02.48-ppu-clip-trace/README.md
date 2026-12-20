# 02.48 · 逐核追踪范数、裁剪系数与向量写出

[计划](plan.md) · [追踪入口](../02.47-ppu-dw-clip/scripts/bench.cu) · [脱敏脚本](scripts/trace.py) · [逐段结果](reports/results.md)

在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库及 02.32 分析依赖和 02.46 的分析模块和 02.47 的结果。设备复测依赖 02.47 的代码和 SDK和 PyTorch 2.13.0。先确认原分配的 ZW-M890P 卡 7 空闲，再独立构建。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```

运行 `python3 -B scripts/plot.py` 可用02.46 和本课的汇总表重建[按内核时间对比定比缩放和动态裁剪](reports/delivery.svg)。
