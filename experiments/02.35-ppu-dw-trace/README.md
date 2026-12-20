# 02.35 · 追踪最后一次转换和此前四个 GEMM

[02.34](../02.34-ppu-cast/reports/results.md) 中向量转换提升了整个批次的速度。这里用 02.32 和 02.34 的相同设备函数，分别核算四个 GEMM 与末尾转换的时间。

[计划](plan.md) · [设备入口](scripts/trace.cu) · [追踪脚本](scripts/trace.py) · [结果](reports/results.md)

在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库及 02.32 分析依赖和 02.34 结果。设备复测依赖 02.34 的 SDK 与头文件和 PyTorch 2.13.0。先确认原分配的 ZW-M890P 卡 7 空闲，再独立构建。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
