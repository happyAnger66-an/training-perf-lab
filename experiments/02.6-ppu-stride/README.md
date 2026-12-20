# 02.6 · 让一个 warp 算四块输出

[上一课](../02.5-ppu-gemm/reports/findings.md) 的 4096 方阵中，PPU 的 V4 WMMA 慢于 V3 寄存器分块。这次只用 ZW-M890P 拆开两个问题。改变物理行跨度能否缩短 V4 的耗时？改成每个 warp 复用输入块又会怎样？

![加载次数对比与两次实测汇总](figures/reuse.svg)

## 先看一小步

[打开交互动画](figures/warp-reuse.html)（下载后可离线播放、暂停、单步查看） · [查看循环动图](figures/warp-reuse.gif)

先点「加载 A0」，数一数左右各有几份蓝色 A0。再依次点「算 C00」「算 C01」。左边换了一个 warp，右边沿用同一份 A0，搭配的输入从 B0 换成 B1。点「回顾」可以看全四种配对。

把 A 的两块按行记为 A0、A1，把 B 的两块按列记为 B0、B1。图里每个 A、B 和 C 都是 16×16 的小矩阵。只看 K 方向的一步，四次矩阵乘加更新同一片 32×32 输出。

```text
C00 += A0 × B0      C01 += A0 × B1
C10 += A1 × B0      C11 += A1 × B1
```

[原版 tensor16](../02.3-cuda-gemm/scripts/kernels.cuh) 让四个 warp 各负责一块 C。warp 0 与 1 都加载 A0，warp 2 与 3 都加载 A1。B 也有类似的重复。四块 C 一共需要 8 次片段加载。

[复用版 reuse.cuh](scripts/reuse.cuh) 让同一个 warp 保留四块累加器。它先加载 A0、A1、B0、B1，再完成四次矩阵乘加。加载数从 8 降到 4。每块 BF16 输入是 16 × 16 × 2 = 512 字节，所以每步相应的逻辑输入量从 4096 B 降到 2048 B。4 次乘加仍需 4 × 2 × 16³ = 32768 FLOP。只按这一步的输入片段计算，复用强度从 8 提到 16 FLOP/B。这个口径不含输出、缓存和实际显存事务，与 02 的整矩阵理想算术强度不同。

## 逐行读代码

1. 先看 `warp = threadIdx.x / 32`。在这里使用 PPU 的 CUDA 兼容编程接口。每个 block 依旧是 128 个线程，逻辑上分成四个 warp，用 `warp/2` 和 `warp%2` 找到它们在 2×2 网格里的位置。
2. `Rows` 和 `Cols` 表示一个 warp 沿行、列各算几块。代入 2 和 2，每个 warp 负责 32×32，每个 block 覆盖 64×64。4096÷64=64，所以网格为 64×64。
3. `fa[Rows]`、`fb[Cols]` 保存本步的输入。双重循环里的 `mma_sync` 组合每一对输入，结果累加到 `fc[i][j]`。
4. K=4096，每次推进 16，循环 256 步。循环结束才执行 `store_matrix_sync`。复用节省了加载，同时增加了活跃的累加器，块数和寄存器需求都会变化。

**练习**：只设 Rows=1、Cols=2，哪一侧输入会复用？每个 block 覆盖多少行、多少列？先自己算，再对照[追踪结果](reports/trace.csv)中的 grid。这里 grid 按列方向、行方向、深度的顺序记录。

[实验计划](plan.md) · [实测报告](reports/results.md) · [步长原始数据](data/) · [复用原始数据](data/reuse/) · [独立追踪](data/trace/)

## 复现

在仓库根目录运行以下命令。离线复算只需 Python 3.10+ 标准库，保留默认断言。先核对三份 SHA-256 清单及生成的内核，再重建统计表和图。

```bash
cd experiments/02.6-ppu-stride
python3 scripts/analyze.py
python3 scripts/plot.py
```

使用相同的 PPU SDK 2.2.1 和 PyTorch 2.13.0 环境在独占节点复测。检查上节 env.sh 的路径和物理 7 号卡可见性。保留 02.3 和 02.5 代码目录，输出分别使用三个全新目录，串行执行。复测可使用归档后的合并脚本，首项实验采集时还未加入 TEST_REUSE 条件分支，默认编译路径保留原计时逻辑。

```bash
set -e
bash scripts/run.sh measure stride
bash scripts/run.sh reuse reuse
bash scripts/trace.sh trace
```

只归档每个目录的 SHA256SUMS 及所列文件。分别放入独立副本的 data、data/reuse、data/trace。不要覆盖旧记录。追踪另编译共享库，通过 PyTorch Profiler 捕获，保留设备事件字段。
