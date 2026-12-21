# 02.495 · 加上一份梯度，峰值估算改善多少？

![切分点与实际峰值](reports/peak.svg)

离线读取 [02.487](../02.487-ddp-staged-microbatches/reports/summary.csv) 的每卡 4096 行完整批和均分每段同步，四次观测各自取整后相同。用这两点标定 78 MiB 固定项和每 1024 行 70 MiB。比较只看最大段与对后段加 64 MiB 的模型。后者只对 N 生效，因为 Z 在预热后保留已建立的梯度视图。

| 数据 | 只看最大段 MAE | 考虑梯度 MAE | 后者最严重低估 |
|---|---|---|---|
| [02.491](../02.491-ddp-split-sweep/reports/prediction.csv) N，28 点 |37.56|5.99|17.00|
| 同轮 Z，28 点 |2.14|2.14|6.00|
| [02.492](../02.492-ddp-split-holdout/reports/prediction.csv) N，64 点 |18.12|8.26|18.00|

单位都是 MiB，误差定义为观测减预测。64 个独立课次的配置中仍有 56 项低估超过 1 MiB。多档包含相同切分点和两种子，不是独立抽取的模型。近似公式适合缩小扫描范围，不能直接定显存预算。分析后执行 `python3.10 -B scripts/render.py` 重绘。

## 口径与复算

2026-12-22。两平台沿用 [02.320](../02.320-ddp-buckets/README.md) 的 16 层残差 MLP 和运行时。H200 用户标签（设备 L20X，NV18，CC 9.0）和 ZW-M890P，各双机 16 卡，按各课所列行数，BF16 计算、FP32 梯度。时间列单位为 μs，正文按需换算为 ms。

[预设](plan.md) · [统计](reports/summary.csv) · [对照](reports/paired.csv) · [代码](scripts/analyze.py)。在本目录运行 `python3.10 -B scripts/analyze.py`，输入来自文中列出的课次，复用 02.316 的 CSV 写入函数。
