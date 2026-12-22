# 02.522 · 限制 NCCL 线程块，整步能快多少

[计划与判据](plan.md) · [历史数据复算](reports/historical.csv) · [启动](scripts/run.sh) · [分析](scripts/analyze.py)

本次完成了历史测量的逐窗复算和新实验的启动、审核脚本。新分配随后在 SSH 握手阶段超时，未采到新的 CTA 对照数据。下面所有数字来自 [02.319 的 H200 归档](../02.319-communication-gemm/data/h/)，不说明任何 CTA 设置已经提速。

## 先算需要改善多少

BF16 4096×4096×4096 GEMM 与异步 AllReduce 没有数据依赖。每个窗口先取各模式最慢 rank 的耗时。若要取得 1.03 倍加速，异步耗时需要小于串行耗时除以 1.03。逐窗计算余量，再取 9 窗中位数。

```text
余量 (μs) = 串行耗时 / 1.03 − 异步耗时
```

| 节点 × 每节点卡数 | AllReduce | GEMM 次数 | 速度比 A / B | 余量 μs A / B | 胜出窗 |
|---|---:|---:|---:|---:|---:|
| 1×8 | 256 MiB | 1 | 0.893 / 0.890 | −182.0 / −188.5 | 1/18 |
| 2×8 | 256 MiB | 1 | 0.935 / 0.944 | −143.1 / −127.8 | 1/18 |
| 1×8 | 256 MiB | 4 | 1.141 / 1.141 | +161.5 / +160.3 | 18/18 |
| 2×8 | 256 MiB | 4 | 1.193 / 1.190 | +267.3 / +251.0 | 18/18 |
| 2×8 | 64 MiB | 4 | 1.329 / 1.324 | +242.9 / +239.3 | 18/18 |

负值表示在串行时间不变时，异步时间离门槛还有多少差距。以双机 256 MiB 配 1 次 GEMM 为例，首轮典型差距约 143 μs。该量只是历史样本的时间预算；优化也可能拖慢串行归约。因此新实验额外比较候选异步与相同轮次默认配置的更快方案。只看异步除以同一组串行可能高估收益。

## 在新分配复测

按 [NCCL 2.30.7 调优说明](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/troubleshooting/performance_and_tuning.html)扫描 NCCL_MAX_CTAS，限制每个通信内核的线程块数量，实际并发占用的 SM 数还需单独测量。复用 [02.521 启动器](../02.521-h200-nccl-paths/scripts/launch.sh) 的 overlap 模式与 [02.319 原始负载](../02.319-communication-gemm/scripts/bench.py)。两个节点必须来自同一双机作业，脚本目录共享，GPU 全部空闲，网络和解释器布局与 02.521 一致。脚本只启动测量进程，遇到其他负载会退出。

在本课目录执行，要求 Python 3.10+。离线命令不需要 GPU。

```bash
python3 -B scripts/analyze.py --historical
python3 -B scripts/test_analysis.py
```

在 master 的共享实验目录执行以下命令。OUT 指向全新的共享绝对路径。每个布局 8 组独立进程，先双节点再单节点。两节点的控制变量随启动参数传递。必须等两端空闲检查和所有输出校验通过再比较。

```bash
bash scripts/run.sh "$OUT" 25900
python3 -B scripts/analyze.py --data "$OUT" --dest reports
```

sweep.csv 记录四种计时模式，candidates.csv 记录相对默认较快方案的两轮比值与复测标志。请仅归档校验清单内的文件和清单，排除 private。历史归档与当前复测不可混合。
