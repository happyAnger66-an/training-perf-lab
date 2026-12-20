# 02.44 · 事件与设备内核的末批边界配对

[计划](plan.md) · [插桩](scripts/instrument.py) · [脱敏追踪](scripts/trace.py) · [结果](reports/results.md)

在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库及 02.32 分析依赖和 02.43 的分析函数。设备复测依赖 02.42 的源文件、SDK 与头文件和 PyTorch 2.13.0。先确认原分配的 ZW-M890P 卡 7 空闲，再独立构建。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```

运行 `python3 -B scripts/plot.py` 可用本课逐次配对表重建[同一调用的两种尾部长度](reports/paired.svg)。
