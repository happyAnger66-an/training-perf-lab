# 02 · 计算量增长 64 倍，为什么延迟只增长约 11 倍？

[第一课实测](../01-gemm/reports/worker-gemm-clean.md)中，M 从 64 增到 4096，延迟从 18.864 μs 增到 212.944 μs。先从每个字节能支持多少次计算入手。

## 手算 BF16 投影

令 A[M,K] 乘 B[K,N] 得到 C[M,N]。每次乘加算两次浮点运算，故 F = 2MKN。若 A、B 各读一次，C 写一次，逻辑字节数 Q = 2(MK + KN + MN)。算术强度 I = F/Q，单位 FLOP/B。

当 K=N=4096 时，I = M/(1 + M/2048)。M=64 时，B 占 32 MiB，A 和 C 合计仅 1 MiB。M=4096 时，B 仍为 32 MiB，全部逻辑流量增至 96 MiB。计算量变成 64 倍，逻辑流量只变成 2.91 倍。每读入一份权重可以服务更多 token。

## 用两个参照估算时间

用大块设备内复制得到有效带宽 B（TB/s），用 8192 方阵得到 BF16 参考算力 P（TFLOP/s）。取十进制单位。假设计算与访存可以充分重叠。

- 访存时间为 Q / (B × 10⁶) 微秒，计算时间为 F / (P × 10⁶) 微秒。
- 取二者较大值作为理想时间，等价吞吐为 min(P, B × I)。
- 两条线在 I = P/B 相交。试把测量值代进去，判断 M=256 在交点哪一侧，再看[实测报告](reports/worker-roofline.md)。

这个模型省略了调度开销、并行度、缓存命中和时钟变化。Q 是逻辑流量，测算真实 HBM 流量还需要硬件计数器。

## 复现

在仓库根目录执行，选择一张空闲卡。以下示例中 7 是可见设备设置前的物理索引。使用与设备匹配的 PyTorch 环境。每次写入新目录，避免覆盖前次数据。

```bash
set -e
mkdir -p runs
out="runs/roofline-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
CUDA_VISIBLE_DEVICES=7 python experiments/02-roofline/scripts/roofline.py > "$out/results.jsonl"
CUDA_VISIBLE_DEVICES=7 python experiments/02-roofline/scripts/compare_warmup.py > "$out/warmup.jsonl"
```

本地无需 GPU 即可运行 `python experiments/02-roofline/scripts/analyze_roofline.py` 复算仓库内的报告。新测量可通过 `python experiments/02-roofline/scripts/analyze_roofline.py "$out"` 分析。

[官方规格、达成率和时间换算](reports/h200-comparison.md)

[交互教程 · 读懂 Roofline](article/index.html) · [博客在线版](http://www.xiaoanger.com/topics/ai-system-performance/ai-infra/inference-engine/inference-optimization/roofline/)
