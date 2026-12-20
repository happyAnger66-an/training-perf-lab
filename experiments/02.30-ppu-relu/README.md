# 02.30 · 接上 ReLU 反向，验证下一层何时开始消费

[02.29](../02.29-ppu-markers/reports/results.md) 中首个 dX 内核结束与设备事件有时相差 231 μs。这里给 dX 接上下游内核，直接量两者之间的时间。保存的 X 为 0 或 1，模拟上一层 ReLU 输出。四个微批均计算 dZ=1[X>0]·dX，第一批独立执行，其余三批一次执行。

[方案](plan.md) · [原始调度代码](scripts/consumer.cuh) · [时间与结论](reports/results.md) · [逐次数据](reports/calls.csv)

每条记录的 before、during、after 分别为追踪前、中、后八次执行。每个向量从同一生产起点记录 G1、G4、首个 dX 标记（plain 无标记，用 −1 表示）、第一批 ReLU 结束事件以及消费流最后的 dW 结束事件。两流最终时间取后两项最大值。每次测量都执行完整计算。验证在每组末尾执行。

在本目录运行 `python3 -B scripts/analyze.py`，依赖 Python 3.10+ 标准库和 02.28 的解析依赖。设备复测需要 02.26 的夹具、头文件与 SDK 环境以及 PyTorch 2.13.0，先确认原分配的卡 7 空闲。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```

初测标签沿用了此前的策略名，整批数据已隔离在 [excluded](excluded/README.md)。修正编号和标签后重新编译、独立重跑两次。本文所有结果仅来自 data。
