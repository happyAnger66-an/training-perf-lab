# 平均每批都多 4 ms，为什么整窗吞吐不同？

沿用 [02.350](../02.350-ddp-supply/README.md) 的双机 SGD 和校验协议。仅 rank 0 有额外等待，128 个计时步总预算均为 512 ms。uniform 每批停 4 ms，fixed 每四批的第一批停 16 ms，rotate 将慢批在四批内轮换。训练样本顺序不动。每组 16 步预热，统计最慢 rank 整窗均值，两轮换种子反序。初次失败和修复见预设，仅收录完整重跑。

记录每批实际 worker 编号，据此累计分配的等待预算。四名 worker、预取因子 2 时，最重 worker 份额从 fixed 的 100% 降至 rotate 的 25%。PPU 吞吐 1.169 / 1.148 倍，其他卡设备间隔 p95 从 6.51 / 6.24 ms 降至 3.54 / 3.66 ms。保留 fixed 改五名 worker 时，最大份额为 7/32，吞吐相对四名为 1.168 / 1.150 倍。

H200 同样的四名 worker、因子 2 下，轮换相对固定为 1.001 / 0.896 倍。分配更均匀不保证端到端更快。四名 worker、因子 1 的 PPU 轮换提速也仅 5.4% / 9.4%。要同时观察供给、队列和消费速率。

## 口径与复算

2026-12-22。两平台沿用 [02.320](../02.320-ddp-buckets/README.md) 的 16 层残差 MLP 和运行时。H200 用户标签（设备 L20X，NV18，CC 9.0）和 ZW-M890P，各双机 16 卡，每卡 2048 行，BF16 计算、FP32 梯度。时间列单位为 μs，正文按需换算为 ms。

[预设](plan.md) · [逐卡记录](data/) · [统计](reports/summary.csv) · [对照](reports/paired.csv) · [代码](scripts/bench.py)。本目录运行 `python3.10 -B scripts/analyze.py`，重采按 [02.319](../02.319-communication-gemm/README.md) 的命令取 2 节点，保留 02.320 模型。
