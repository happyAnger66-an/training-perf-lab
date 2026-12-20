# 02.24 · 让上游直接写进合批后的 G

[02.22](../02.22-ppu-producer/reports/results.md) 先分别生产 G 再拼接。[02.23](../02.23-ppu-overlap/reports/results.md) 看到提前搬运的区间只能部分重叠。这里利用两个条件。G 的各批目标地址可以提前确定，反向开始时 X 已经保存，可以先搬 X。

[计划](plan.md) · [双流代码](scripts/bench.cu) · [结果](reports/results.md) · [逐种子数据](reports/events.csv) · [稳定性](reports/gates.csv)

本目录执行 `python3 -B scripts/analyze.py`。需要 Python 3.10+ 标准库和 02.22 的分析依赖。每组数字是从开始生产 G 到最终 dW 就绪的设备事件时间。

若重新采样，保留 02.3、02.5、02.17、02.18 环境与头文件，核对原分配的 ZW-M890P 7 号卡空闲，在新目录顺序运行。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
