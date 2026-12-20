# 02.22 · 让上游与梯度累加共享同一张卡

[02.21](../02.21-ppu-arrival/reports/results.md) 把微批到达时刻当作已知条件。这里在生产流计算 G=UQ，消费流收到就绪事件后计算 dW=ΣGᵢᵀXᵢ。五种方案都计入四次上游 GEMM，起点为第一批生产前，终点为最终梯度写完。所有输入已驻留同一张卡。使用两个非阻塞流、各自独立的库句柄和设备事件。

[计划](plan.md) · [双流代码](scripts/bench.cu) · [实测](reports/results.md) · [每批就绪及完成时刻](reports/events.csv) · [模型偏差](reports/prediction.csv)

在本目录用 Python 3.10+ 标准库运行 `python3 -B scripts/analyze.py`，保留 02.7、02.17、02.18、02.21 的解析依赖与 02.21 的原始数据。分析按每窗的四个 G 完成时刻、最终写入时刻和最后一批后的等待时间分别统计中位数，尾部中位数未必等于两个中位数相减。

复测需要 02.3、02.5、02.17、02.18 的头文件和环境。先确认原分配的 ZW-M890P 7 号卡空闲，保留旧数据。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
