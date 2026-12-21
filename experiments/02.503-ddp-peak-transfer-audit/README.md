# 02.503 · 单模型分配能否帮助估算带供数的整窗峰值？

离线回算。保留 02.501 的请求量公式作 nominal。按同平台、同切分、同清梯度策略，取 [02.497](../02.497-ddp-peak-requests/README.md) 单模型两种子 allocated 增量中位数的均值，加 48 MiB 双槽得到 kept。用 [02.499](../02.499-ddp-cache-control/README.md) 重做得到 cleared。核对 [02.501](../02.501-ddp-request-transfer/README.md) 和 [02.502](../02.502-ddp-request-sources/README.md) 各平台 48 组。源和目标种子分离，未对目标拟合，属于已见尺寸的回顾性检验。

|平台|平均绝对误差 nominal / kept / cleared|最坏低估 nominal / kept / cleared|
|---|---|---|
| H |7.17 / 1.14 / 1.16|17.00 / 2.25 / 3.00|
| P |5.87 / 1.16 / 2.25|11.88 / 0.125 / 1.50|

单位 MiB。平均误差按配置级分配增量中位数等权，最坏低估对照每个配置最坏窗口。under_1 计低估中位数超过 1 MiB 的组数。kept 降低了平均误差，在 H 仍有 4 组低估超过 1 MiB。相同模型、相同尺寸和分配器环境才有可比性。这里的最大值没有安全上界的含义，下一步应冻结估计、换种子或改变共存对象再测。

[逐点](reports/paired.csv) · [汇总](reports/summary.csv) · [代码](scripts/analyze.py)。本目录运行 `python3.10 -B scripts/analyze.py`。无需 GPU。
