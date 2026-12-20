# 02.7 · 一个 warp 算到多大开始变慢？

从[上一课的输入复用](../02.6-ppu-stride/README.md)出发，只改变 [reuse.cuh](../02.6-ppu-stride/scripts/reuse.cuh) 的 Rows、Cols。先看 4×4 和 4×8。两者的理论驻留上限相同，4×8 每步加载 12 个输入片段就能做 32 次矩阵乘加，为什么反而更慢？

![各分块的吞吐和资源](figures/tiling.svg)

**读图练习**　先算每线程平均保留的 FP32 输出元素数，即 8 × Rows × Cols。再对照图中寄存器与局部内存两列，最后看[反汇编证据与解释](reports/results.md)。

每个 K 步中，R×C 个输出片段需要 8192RC FLOP 和 512(R+C) 字节的 BF16 输入片段，得到 16RC/(R+C) FLOP/B。这个口径忽略缓存、额外局部访存和最终输出。全矩阵理想算术强度在本实验中保持不变。

[实验计划](plan.md) · [首轮](reports/main.csv) · [扩展轮](reports/extended.csv) · [测试源码](scripts/bench.cu) · [原始采样](data/)

## 本地复算

在本课目录，Python 3.10+ 标准库即可。保留默认断言。

```bash
python3 scripts/analyze.py
python3 scripts/plot.py
```

## 单卡复测

在相同 SDK 和 PyTorch 环境的空闲节点，保留相邻 02.3、02.5、02.6 目录。核对 02.5 的 env.sh 路径以及物理卡 7 的可见性。在本课目录使用全新的输出目录，顺序执行。

```bash
set -e
bash scripts/run.sh run-main main
bash scripts/run.sh run-extended extended
bash scripts/isa.sh run-extended run-isa
```

从前两个目录分别取 SHA256SUMS 和所列文件，第三个取 ISA.sha256 和 accesses.isa，置于独立副本的 data/main、data/extended、data/isa 下复算。无需复制二进制。首轮使用合并前的六组代码，归档版默认分支保留相同逻辑。扩展轮另用 nvcc --resource-usage 复查过静态栈大小。

可选硬件计数器探测须在正常计时结束后独立执行。在本次环境下未能拿到结果。以下命令仅用于诊断，输出不纳入统计。

```bash
source ../02.5-ppu-gemm/scripts/env.sh
source /usr/local/PPU_SDK/asight/envsetup.sh
CUDA_VISIBLE_DEVICES=7 timeout 90 acu --section Occupancy --csv --kernel-name reuse \
  --launch-skip 4 --launch-count 1 --kill yes ./run-main/bench 42 probe.jsonl
```
