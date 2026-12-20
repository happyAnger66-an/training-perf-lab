# 02.27 · 把首个 dX 放在第二批 G 之前

[02.26](../02.26-ppu-backward/reports/results.md) 表明整组最快的顺序可能让第一批等待更久。本课复用 [双梯度夹具](../02.26-ppu-backward/scripts/backward.cuh)，只改两条流的调度顺序。所有策略等待 dX、dW 两个结束事件。

[计划](plan.md) · [调度](scripts/bench.cu) · [分析](reports/results.md)

本目录运行 `python3 -B scripts/analyze.py`，使用 Python 3.10+ 标准库及 02.26 分析依赖。comparison.csv 统一以 head 为基线，paired.csv 按计划拆开控制变量，正的 delta_us 表示候选更晚。

设备复测依赖 02.26 的头文件、对应环境与原分配空闲卡 7，保留此前目录。在本目录运行。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
