# 02.406 · 少搬一点能更快吗？

[相对时间和峰值](reports/relative.csv) 中 direct_over_case 是所选步时除以完全均分步时，case_over_local 是本地步时除以所选步时。每对共 8192 行，固定八对跨机同向，双种子。

7168 行时保留 5376 行可把每步总发送从 144 减至 84 MiB，但仍需重算 4 层。相对完全均分，H200 耗时增至 1.214/1.107 倍，PPU 增至 1.249/1.250 倍。保留 4352 行可免重算，H200 实测 367.00 MiB 超出 360 MiB，PPU 354.50 MiB 合格但耗时仍多约 1.9%。这些离散点无法证明全局最优。

## 口径与复算

2026-12-22。两平台沿用 [02.320](../02.320-ddp-buckets/README.md) 的 16 层残差 MLP 和运行时。H200 用户标签（设备 L20X，NV18，CC 9.0）和 ZW-M890P，各双机 16 卡，按各课所列行数，BF16 计算、FP32 梯度。时间列单位为 μs，正文按需换算为 ms。

[预设](plan.md) · [逐卡记录](data/) · [统计](reports/summary.csv) · [对照](reports/paired.csv) · [代码](scripts/bench.py)。本目录运行 `python3.10 -B scripts/analyze.py`，重采按 [02.319](../02.319-communication-gemm/README.md) 的命令取 2 节点，保留 02.320 模型以及 02.379、02.380、02.382、02.392（含 predict.py）、02.400 中本课实际导入的脚本及其依赖。
