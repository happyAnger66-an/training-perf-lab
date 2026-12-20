# 02.52 · 多梯度联合裁剪的逐核追踪

[计划](plan.md) · [追踪入口](../02.51-ppu-dw-global-clip/scripts/bench.cu) · [脱敏脚本](scripts/trace.py) · [逐段结果](reports/results.md)

在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库及 02.32 分析依赖和 02.51 的结果。设备复测依赖 02.51 的代码和 SDK和 PyTorch 2.13.0。先确认原分配的 ZW-M890P 卡 7 空闲，再独立构建。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
