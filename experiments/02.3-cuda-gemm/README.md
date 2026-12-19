# 02.3 · 从一个线程算一个数到一个 Warp 算一块矩阵

[逐步讲解与静态分析](reports/kernel-design.md) · [四个手写版本](scripts/kernels.cuh) · [cuBLAS、校验和计时](scripts/bench.cu) · [编译记录](data/resources.txt) · [CPU 校验](data/index-check.txt)

目标是用同一组输入比较五种实现。两次 H200 实测已完成，均通过数值校验。

[实测报告](reports/h200.md) · [吞吐图](figures/speed.svg) · [完整对照](reports/comparison.csv) · [首组数据](data/run1/) · [复测数据](data/run2/)

复算命令（本课目录）

```bash
(cd data/run1 && sha256sum -c SHA256SUMS)
(cd data/run2 && sha256sum -c SHA256SUMS)
python3 scripts/compare.py
```

## 从哪里开始读

1. 读 V1 的 row、col 和累加循环，找出谁写 C[17,19]。
2. 读 V2 两次块内同步，判断重用一份共享内存之前哪些线程仍可能在读取。
3. 读 V3 的 4 × 4 外积，计算每个线程从共享内存取回 8 个值后能执行多少次乘加。
4. 读 V4 的四个 Warp 如何分配 32 × 32 的输出。对照 [SM90 指令与资源](data/resources.txt)。
5. 最后看 V5 为何把 B 放到 A 前面传入 cuBLAS。

## 离线检查

从本课目录运行。需要支持 BF16 的 nvcc 和 cuBLAS、带 OpenMP 的 g++、支持 SM90 的 ptxas 和 cuobjdump。如果工具没有装在同一路径，设置 CUDA_TOOLS 为后两者所在的 bin 目录。

```bash
bash scripts/offline.sh
```

本地使用 nvcc 11.5 编译并链接 SM80 对照程序，再把 compute_80 PTX 交给 ptxas 12.9 以 SM90 为目标汇编。运行时采用的原生 SM90 构建可能选择不同的优化和资源分配。CPU 版使用 256 个 OpenMP 线程模拟一个 Block，WMMA 使用逐 Warp 的矩阵运算模型。它覆盖了索引，无法验证真实设备的数值行为、调度和性能。

## H200 上机步骤

在空闲、可独占的 GPU 上，从本课目录执行。需要支持 sm_90 的 CUDA Toolkit、cuBLAS、nvidia-smi 与 Python 3。脚本不修改时钟、功耗或已有任务。

```bash
CUDA_VISIBLE_DEVICES=7 bash scripts/run.sh
```

- 预检和结束检查都会核对卡上计算进程。中途仍需避免干扰。所有输入按行优先存放，BF16 输入，FP32 累加和输出。仅支持各维为 64 的正整数倍，驱动使用固定形状。
- 先做 M=128、N=192、K=64 的非方阵逐元素 CPU 参考校验。方阵为 1024、2048、4096，CPU 各抽查 257 个输出。四种手写实现均与 cuBLAS 全量对比。随机元素选自 −1 到 1、间隔 1/8 的离散集合，乘积与中间和在本实验范围内可由 FP32 精确表示。任何不匹配都会中止。
- 每种形状轮换五种实现的顺序，共五轮。每次先预热 5 次，再计时 11 个窗口，每窗口分别连续执行 32、8、4 次。CUDA Event 测量单个窗口，除以次数后记录微秒。计算每轮中位数，再取五轮中位数。这里比较短时调用，不能直接外推持续训练。
- 输出到仓库 runs 下的独立目录。raw.jsonl 包含正确性记录和 825 个计时窗口，summary.csv 包含 15 组汇总。编译器资源见 build.log，测试环境见 toolchain.txt、before.csv 和 after.csv。复算用 `python3 scripts/analyze.py 路径/raw.jsonl`。正式结果需在确认记录完整、脱敏后放入 data 和 reports。
