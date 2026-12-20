# 02.268 · 完整训练窗追踪与更换样本复验缩小验证集的选择偏差

[计划](plan.md) · [追踪入口](../02.267-ppu-train-relu-stop-subset-3600/scripts/variants.py) · [脱敏脚本](scripts/trace.py) · [逐段结果](reports/results.md)

在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库及 02.32 分析依赖和 02.267 的结果。设备复测依赖 02.267 中列出的全部依赖及其脚本、02.125、02.145、02.183、02.209、02.217、02.221、02.223、02.109、02.105、02.101、02.99、02.95、02.93、02.91、02.89、02.79 的代码和 SDK 和 PyTorch 2.13.0。先确认原分配的 ZW-M890P 卡 7 空闲，再独立构建。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
