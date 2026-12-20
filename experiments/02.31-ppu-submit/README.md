# 02.31 · 同一组梯度也会有两种等待时间吗？

[02.30](../02.30-ppu-relu/reports/results.md) 中 front_wait 的两次构建在相同形状上表现不同。本课让每次构建都测相同两份输入，保持四批计算和中间事件，单独改变首批 ReLU 与第二批 G 的提交顺序和流间依赖。

[预设方案](plan.md) · [设备代码](scripts/consumer.cuh) · [结果](reports/results.md) · [每次调用](reports/calls.csv)

Python 3.10+ 标准库。保留 02.28 的分析依赖。本目录运行以下命令。

```bash
python3 -B scripts/analyze.py
python3 -B scripts/plot.py
```

设备复测需要 02.26 的夹具、相关头文件与 PyTorch 2.13.0。检查原分配的 ZW-M890P 卡 7 空闲后另建数据目录。第二个参数只控制案例顺序，两次均使用输入种子 42、142。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure 42
bash scripts/run.sh new/data/replicate 142
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
