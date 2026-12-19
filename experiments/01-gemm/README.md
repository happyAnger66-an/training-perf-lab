# 01 · 为什么相同的 GPU 跑不同形状的矩阵乘法，吞吐差别很大？

计算 A[M,K] × B[K,N] → C[M,N]。把 M 看作参与一次投影的 token 数。固定 K=N=4096，先预测 M 从 64 增至 4096 时耗时会不会也增加 64 倍。

在仓库根目录运行 `bash experiments/01-gemm/run.sh`。脚本使用当前可见的第一张 CUDA 卡，预热后用 CUDA Event 逐次计时，复用输入和输出缓冲区。分配、随机初始化和主机传输均不计入。相同输入可能命中缓存。

## 手算一行

一次乘加按两次浮点运算计，计算量约为 2MNK。若 M=N=K=4096，耗时假设为 0.25 ms，则吞吐约为 550 TFLOP/s。这个数只用于验算公式。

BF16 下，每个输入读一次、输出写一次的理想数据量为 2(MK+KN+MN) 字节。计算量除以该数据量得到理想算术强度。它没有计入缓存和重复读取，不能直接当作实测 HBM 流量。

## 复盘

1. 对照每个 M 的中位数与 P90。若波动很大，先检查共享负载并重复实验。
2. 比较 M=64 与 4096 的吞吐和算术强度，写下可能的瓶颈，下一课用带宽测量验证。
3. 复制 [记录模板](../../reports/template.md) 写下结论。单算子吞吐不能直接当作完整训练的 MFU。

## 正式复测

上面的 run.sh 对应单轮试跑。根据当时的执行记录重建了五轮入口，复用同一个 Python 进程，每组预热 500 次、测量 200 次。选定空闲卡后在仓库根目录执行。

```bash
mkdir -p runs
CUDA_VISIBLE_DEVICES=7 python experiments/01-gemm/scripts/repeat.py > "runs/gemm-$(date +%Y%m%d-%H%M%S).jsonl"
```

[试跑记录](reports/worker-gemm-smoke.md) · [正式结果](reports/worker-gemm-clean.md) · [原始数据](data/)
