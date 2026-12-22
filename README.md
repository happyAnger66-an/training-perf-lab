# Training Performance Lab

用 H200 和 PPU 学习分布式训练性能建模。每一课先写下预测，再运行实验，最后用测量结果解释误差。

主线阅读为 Animesh Jain 的 [What Is the Fastest Way to Train Kimi K3 on 512 GB300s?](https://anijain2305.github.io/posts/kimi-k3-roofline/)。原文的 GB300 数据用于理解方法，各设备的性能参数以本地实测为准。

## 先看训练全景

[训练优化总纲](docs/roadmap.md) · [六站主线](docs/roadmap.md#第一次走主线) · [按现象排查](docs/roadmap.md#按现象排查) · [大模型训练路线](docs/roadmap.md#走向大模型训练)

[![一次 DDP 更新的四条时间线与学习入口](docs/training-map.svg)](docs/roadmap.md#按图定位)

**当前在梯度同步与参数更新的交界处**　[02.320 梯度何时就绪](experiments/02.320-ddp-buckets/README.md) → [02.523 能隐藏多少通信](experiments/02.523-overlap-budget/README.md) → [02.526 压缩开销拆解](experiments/02.526-ddp-compression-cost/README.md) → [02.527 从回调到参数更新](experiments/02.527-ddp-update-timeline/README.md) → [02.528 单机 8 卡对照](experiments/02.528-ddp-single-node/README.md) → [02.529 拆开 SGD 更新区间](experiments/02.529-ddp-nsys/README.md)

[第一次运行](#第一次运行) · [按课次找实验](#实验档案) · [训练实测练习](reports/study-20261222.md) · [离线复算](#离线复算)

## 实验档案

<!-- courses:start -->

共 **9 个主题 · 46 个分支 · 531 个课次**。展开主题，再展开分支，按课号查代码、采样和结果。

<details>
<summary><strong>01　性能建模与硬件基线</strong>　·　6 课</summary>

<details>
<summary>从 GEMM 到 Roofline　·　01、02、02.1、02.2</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [01 GEMM](experiments/01-gemm/README.md) | [脚本](experiments/01-gemm/scripts/) | [数据](experiments/01-gemm/data/) | [正式复测](experiments/01-gemm/reports/worker-gemm-clean.md) |
| [02 Roofline](experiments/02-roofline/README.md) | [脚本](experiments/02-roofline/scripts/) | [数据](experiments/02-roofline/data/) | [分析](experiments/02-roofline/reports/worker-roofline.md) · [H200 官方对比](experiments/02-roofline/reports/h200-comparison.md) |
| [02.1 持续算力](experiments/02.1-gpu-sustained-performance/README.md) | [脚本](experiments/02.1-gpu-sustained-performance/scripts/) | [数据](experiments/02.1-gpu-sustained-performance/data/) | [分析](experiments/02.1-gpu-sustained-performance/reports/h200-sustained-performance.md) |
| [02.2 Kernel 分析](experiments/02.2-ncu/README.md) | [脚本](experiments/02.2-ncu/scripts/) | [数据](experiments/02.2-ncu/data/) | [分析](experiments/02.2-ncu/reports/kernel-profile.md) |

</details>

<details>
<summary>PPU 建模与跨硬件对照　·　02.4、02.5</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.4 四节点 PPU](experiments/02.4-ppu-m890p/README.md) | [脚本](experiments/02.4-ppu-m890p/scripts/) | [数据](experiments/02.4-ppu-m890p/data/) | [与 H200 对比及通信建模](experiments/02.4-ppu-m890p/reports/ppu.md) |
| [02.5 PPU 对照实验](experiments/02.5-ppu-gemm/README.md) | [脚本](experiments/02.5-ppu-gemm/scripts/) | [原始数据](experiments/02.5-ppu-gemm/data/) | [GEMM、集合通信与 16 卡预测验证](experiments/02.5-ppu-gemm/reports/findings.md) |

</details>

</details>

<details>
<summary><strong>02　GPU 内核与访存优化</strong>　·　56 课</summary>

<details>
<summary>手写 GEMM、分块、共享内存与流水线　·　02.3、02.6–02.10</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.3 手写 GEMM](experiments/02.3-cuda-gemm/README.md) | [脚本](experiments/02.3-cuda-gemm/scripts/) | [实测数据](experiments/02.3-cuda-gemm/data/) | [实测对照](experiments/02.3-cuda-gemm/reports/h200.md) |
| [02.6 PPU 行跨度与复用](experiments/02.6-ppu-stride/README.md) | [脚本](experiments/02.6-ppu-stride/scripts/) | [原始数据](experiments/02.6-ppu-stride/data/) | [测量与内核追踪](experiments/02.6-ppu-stride/reports/results.md) |
| [02.7 PPU 分块拐点](experiments/02.7-ppu-tiling/README.md) | [脚本](experiments/02.7-ppu-tiling/scripts/) | [原始采样与指令](experiments/02.7-ppu-tiling/data/) | [驻留上限与溢出证据](experiments/02.7-ppu-tiling/reports/results.md) |
| [02.8 PPU 共享内存与同步](experiments/02.8-ppu-shared/README.md) | [脚本](experiments/02.8-ppu-shared/scripts/) | [原始采样与指令](experiments/02.8-ppu-shared/data/) | [向量搬运、填充与第二道屏障](experiments/02.8-ppu-shared/reports/results.md) |
| [02.9 PPU 双缓冲与软件流水线](experiments/02.9-ppu-pipeline/README.md) | [内核与脚本](experiments/02.9-ppu-pipeline/scripts/) | [采样与指令](experiments/02.9-ppu-pipeline/data/) | [等待位置与编译资源](experiments/02.9-ppu-pipeline/reports/results.md) |
| [02.10 PPU 多级流水线](experiments/02.10-ppu-stages/README.md) | [环形缓冲内核](experiments/02.10-ppu-stages/scripts/stages.cuh) | [1～8 级原始数据](experiments/02.10-ppu-stages/data/) | [流水线深度与吞吐](experiments/02.10-ppu-stages/reports/results.md) |

</details>

<details>
<summary>驻留、指令、网格与形状　·　02.11–02.17</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.11 PPU 驻留对照](experiments/02.11-ppu-residency/README.md) | [同内核启动参数](experiments/02.11-ppu-residency/scripts/residency.cuh) | [原始采样](experiments/02.11-ppu-residency/data/) | [64 KiB 两侧的对照](experiments/02.11-ppu-residency/reports/results.md) |
| [02.12 PPU 指令分析](experiments/02.12-ppu-isa/README.md) | [对照内核](experiments/02.12-ppu-isa/scripts/probe.cuh) | [指令和采样](experiments/02.12-ppu-isa/data/) | [等待、地址与复验](experiments/02.12-ppu-isa/reports/results.md) |
| [02.13 PPU 索引迁移](experiments/02.13-ppu-index/README.md) | [测试配置](experiments/02.13-ppu-index/scripts/index_cases.cuh) | [两轮数据](experiments/02.13-ppu-index/data/) | [四至六级交叉对照](experiments/02.13-ppu-index/reports/results.md) |
| [02.14 PPU 形状与库基线](experiments/02.14-ppu-shapes/README.md) | [计时内核](experiments/02.14-ppu-shapes/scripts/bench.cu) | [两次构建](experiments/02.14-ppu-shapes/data/) | [M 和 K 对吞吐的影响](experiments/02.14-ppu-shapes/reports/results.md) |
| [02.15 PPU 网格形状](experiments/02.15-ppu-grid/README.md) | [形状列表](experiments/02.15-ppu-grid/scripts/grid.cuh) | [原始计时](experiments/02.15-ppu-grid/data/) | [同块数对照](experiments/02.15-ppu-grid/reports/results.md) |
| [02.16 PPU 计时窗口](experiments/02.16-ppu-windows/README.md) | [交叉采样脚本](experiments/02.16-ppu-windows/scripts/run.sh) | [原始数据](experiments/02.16-ppu-windows/data/) | [单次与连续发射](experiments/02.16-ppu-windows/reports/results.md) |
| [02.17 训练线性层布局](experiments/02.17-ppu-linear/README.md) | [GEMM 与转置](experiments/02.17-ppu-linear/scripts/linear.cuh) | [双构建计时](experiments/02.17-ppu-linear/data/) | [转置成本与复用](experiments/02.17-ppu-linear/reports/results.md) |

</details>

<details>
<summary>权重梯度、打包与数据到达顺序　·　02.18–02.25</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.18 PPU 权重梯度累加](experiments/02.18-ppu-dw/README.md) | [微批对照](experiments/02.18-ppu-dw/scripts/bench.cu) | [原始计时](experiments/02.18-ppu-dw/data/) | [累加与合批](experiments/02.18-ppu-dw/reports/results.md) |
| [02.19 PPU 累加追踪](experiments/02.19-ppu-beta-trace/README.md) | [设备追踪](experiments/02.19-ppu-beta-trace/scripts/trace.py) | [设备事件](experiments/02.19-ppu-beta-trace/data/) | [7 个内核与 4 个内核](experiments/02.19-ppu-beta-trace/reports/results.md) |
| [02.20 PPU 微批拼接](experiments/02.20-ppu-pack/README.md) | [设备内拷贝与合批](experiments/02.20-ppu-pack/scripts/bench.cu) | [两次独立构建](experiments/02.20-ppu-pack/data/) | [计入拼接开销的收益](experiments/02.20-ppu-pack/reports/results.md) |
| [02.21 PPU 微批到达间隔](experiments/02.21-ppu-arrival/README.md) | [八种分组计时](experiments/02.21-ppu-arrival/scripts/bench.cu) | [两次独立构建](experiments/02.21-ppu-arrival/data/) | [实测分段与错峰回放](experiments/02.21-ppu-arrival/reports/results.md) |
| [02.22 PPU 上游与 dW 双流](experiments/02.22-ppu-producer/README.md) | [每批依赖与提前拷贝](experiments/02.22-ppu-producer/scripts/bench.cu) | [两次独立构建](experiments/02.22-ppu-producer/data/) | [实测关键路径与预测偏差](experiments/02.22-ppu-producer/reports/results.md) |
| [02.23 PPU 双流追踪](experiments/02.23-ppu-overlap/README.md) | [设备区间采集](experiments/02.23-ppu-overlap/scripts/trace.py) | [两次独立构建](experiments/02.23-ppu-overlap/data/) | [分解批内与批间间隙](experiments/02.23-ppu-overlap/reports/results.md) |
| [02.24 PPU 直写合批布局](experiments/02.24-ppu-direct/README.md) | [改变 G 输出地址与 X 拷贝顺序](experiments/02.24-ppu-direct/scripts/bench.cu) | [两次独立构建](experiments/02.24-ppu-direct/data/) | [两段实测及缓冲开销](experiments/02.24-ppu-direct/reports/results.md) |
| [02.25 PPU 拷贝追踪](experiments/02.25-ppu-copy-trace/README.md) | [逐次拷贝与就绪事件](experiments/02.25-ppu-copy-trace/scripts/trace.py) | [两次独立构建](experiments/02.25-ppu-copy-trace/data/) | [提前搬运的实际区间交集](experiments/02.25-ppu-copy-trace/reports/results.md) |

</details>

<details>
<summary>反向传播、提交顺序与舍入　·　02.26–02.36</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.26 PPU 双梯度交付](experiments/02.26-ppu-backward/README.md) | [四微批 dX 和 dW 的顺序](experiments/02.26-ppu-backward/scripts/bench.cu) | [两次独立构建](experiments/02.26-ppu-backward/data/) | [首个 dX 与最终完成时间](experiments/02.26-ppu-backward/reports/results.md) |
| [02.27 PPU 双梯度调度](experiments/02.27-ppu-gradient-order/README.md) | [首批优先与末端分流](experiments/02.27-ppu-gradient-order/scripts/bench.cu) | [两次独立构建](experiments/02.27-ppu-gradient-order/data/) | [双梯度就绪先后与总时间](experiments/02.27-ppu-gradient-order/reports/results.md) |
| [02.28 PPU 双梯度追踪](experiments/02.28-ppu-gradient-trace/README.md) | [末端内核区间分解](experiments/02.28-ppu-gradient-trace/scripts/trace.py) | [两次独立构建](experiments/02.28-ppu-gradient-trace/data/) | [分流交集和内核时长](experiments/02.28-ppu-gradient-trace/reports/results.md) |
| [02.29 PPU 同次时标核对](experiments/02.29-ppu-markers/README.md) | [配对事件与内核](experiments/02.29-ppu-markers/scripts/trace.py) | [两次独立构建](experiments/02.29-ppu-markers/data/) | [首批梯度时标差异](experiments/02.29-ppu-markers/reports/results.md) |
| [02.30 PPU 下游 ReLU 反向](experiments/02.30-ppu-relu/README.md) | [同流与另流消费梯度](experiments/02.30-ppu-relu/scripts/consumer.cuh) | [两次独立构建](experiments/02.30-ppu-relu/data/) | [消费启动与中间标记](experiments/02.30-ppu-relu/reports/results.md) |
| [02.31 PPU 跨流提交顺序](experiments/02.31-ppu-submit/README.md) | [真实反向消费者](experiments/02.31-ppu-submit/scripts/consumer.cuh) | [两次独立构建](experiments/02.31-ppu-submit/data/) | [固定输入的长尾与次序](experiments/02.31-ppu-submit/reports/results.md) |
| [02.32 PPU 梯度写回精度](experiments/02.32-ppu-dw-rounding/README.md) | [随机分数与 FP64 抽检](experiments/02.32-ppu-dw-rounding/scripts/bench.cu) | [两次独立构建](experiments/02.32-ppu-dw-rounding/data/) | [BF16 舍入次数与速度](experiments/02.32-ppu-dw-rounding/reports/results.md) |
| [02.33 PPU 梯度近抵消](experiments/02.33-ppu-dw-cancel/README.md) | [受控的相反贡献](experiments/02.33-ppu-dw-cancel/scripts/bench.cu) | [两次独立构建](experiments/02.33-ppu-dw-cancel/data/) | [舍入误差和累加顺序](experiments/02.33-ppu-dw-cancel/reports/results.md) |
| [02.34 PPU 向量转换](experiments/02.34-ppu-cast/README.md) | [连续 FP32 至 BF16](experiments/02.34-ppu-cast/scripts/bench.cu) | [两次独立构建](experiments/02.34-ppu-cast/data/) | [转换和整组时间](experiments/02.34-ppu-cast/reports/results.md) |
| [02.35 PPU 写回追踪](experiments/02.35-ppu-dw-trace/README.md) | [库调用及转换](experiments/02.35-ppu-dw-trace/scripts/trace.cu) | [两次独立构建](experiments/02.35-ppu-dw-trace/data/) | [内核时间差分解](experiments/02.35-ppu-dw-trace/reports/results.md) |
| [02.36 PPU Lt 混合输出](experiments/02.36-ppu-lt-output/README.md) | [末步更新与执行验证](experiments/02.36-ppu-lt-output/scripts/bench.cu) | [两次独立构建](experiments/02.36-ppu-lt-output/data/) | [查询与执行状态分开核验](experiments/02.36-ppu-lt-output/reports/results.md) |

</details>

<details>
<summary>部分和、合并与并发　·　02.37–02.44</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.37 PPU 末次梯度增量](experiments/02.37-ppu-dw-merge/README.md) | [累加、分离与融合](experiments/02.37-ppu-dw-merge/scripts/bench.cu) | [两次独立构建](experiments/02.37-ppu-dw-merge/data/) | [额外 128 MiB 换 1.065～1.104×](experiments/02.37-ppu-dw-merge/reports/results.md) |
| [02.38 PPU 末次梯度核追踪](experiments/02.38-ppu-merge-trace/README.md) | [逐次核对第四个 GEMM](experiments/02.38-ppu-merge-trace/scripts/trace.cu) | [两次独立构建](experiments/02.38-ppu-merge-trace/data/) | [节省约 160 μs，后处理多约 48 μs](experiments/02.38-ppu-merge-trace/reports/results.md) |
| [02.39 PPU 分槽累加再转 BF16](experiments/02.39-ppu-dw-partials/README.md) | [分数与近抵消输入](experiments/02.39-ppu-dw-partials/scripts/bench.cu) | [两次独立构建](experiments/02.39-ppu-dw-partials/data/) | [实测四槽提速 1.183～1.311×](experiments/02.39-ppu-dw-partials/reports/results.md) |
| [02.40 PPU 分槽 FP32 输出](experiments/02.40-ppu-dw-fp32/README.md) | [六形状与输入拼接](experiments/02.40-ppu-dw-fp32/scripts/bench.cu) | [两次独立构建](experiments/02.40-ppu-dw-fp32/data/) | [四槽 1.099～1.231×，两槽未稳定提速](experiments/02.40-ppu-dw-fp32/reports/results.md) |
| [02.41 PPU 分槽归约追踪](experiments/02.41-ppu-partial-trace/README.md) | [两种输出的尾部开销](experiments/02.41-ppu-partial-trace/scripts/trace.cu) | [两次独立构建](experiments/02.41-ppu-partial-trace/data/) | [两槽收益消耗在何处](experiments/02.41-ppu-partial-trace/reports/results.md) |
| [02.42 PPU 双流分槽交付](experiments/02.42-ppu-partial-arrival/README.md) | [四批实际到达与求和](experiments/02.42-ppu-partial-arrival/scripts/bench.cu) | [两次独立构建](experiments/02.42-ppu-partial-arrival/data/) | [G4 提前，尾部延长](experiments/02.42-ppu-partial-arrival/reports/results.md) |
| [02.43 PPU 两流分槽追踪](experiments/02.43-ppu-partial-overlap/README.md) | [就绪间隔、内核与尾部](experiments/02.43-ppu-partial-overlap/scripts/instrument.py) | [两次独立构建](experiments/02.43-ppu-partial-overlap/data/) | [完成时长接近，分界仍有偏差](experiments/02.43-ppu-partial-overlap/reports/results.md) |
| [02.44 PPU 第四批事件配对](experiments/02.44-ppu-partial-markers/README.md) | [同次事件与内核](experiments/02.44-ppu-partial-markers/scripts/instrument.py) | [两次独立构建](experiments/02.44-ppu-partial-markers/data/) | [五种形状的尾部方向反转](experiments/02.44-ppu-partial-markers/reports/results.md) |

</details>

<details>
<summary>张量表、共享输入与批量 GEMM　·　02.53–02.68</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.53 PPU 独立梯度写出](experiments/02.53-ppu-dw-table-copy/README.md) | [按值传参与展开 1/2/4 组向量](experiments/02.53-ppu-dw-table-copy/scripts/bench.cu) | [两次独立构建](experiments/02.53-ppu-dw-table-copy/data/) | [四向量把后处理降到约 168 μs](experiments/02.53-ppu-dw-table-copy/reports/results.md) |
| [02.54 PPU 写出展开归因](experiments/02.54-ppu-table-trace/README.md) | [核对参数与写出网格](experiments/02.54-ppu-table-trace/scripts/trace.py) | [两次独立构建](experiments/02.54-ppu-table-trace/data/) | [写出内核解释超过 97% 节省](experiments/02.54-ppu-table-trace/reports/results.md) |
| [02.55 PPU 共享 X 的多投影](experiments/02.55-ppu-dw-shared-x/README.md) | [按列拼接后一次 GEMM](experiments/02.55-ppu-dw-shared-x/scripts/shared.py) | [两次独立构建](experiments/02.55-ppu-dw-shared-x/data/) | [四投影变慢，64 投影提速 1.779×](experiments/02.55-ppu-dw-shared-x/reports/results.md) |
| [02.56 PPU 共享输入拼接追踪](experiments/02.56-ppu-shared-trace/README.md) | [核对实际拷贝和 GEMM](experiments/02.56-ppu-shared-trace/scripts/trace.py) | [两次独立构建](experiments/02.56-ppu-shared-trace/data/) | [拼接时间相近，节省取决于原投影](experiments/02.56-ppu-shared-trace/reports/results.md) |
| [02.57 PPU 投影拼接形状扫描](experiments/02.57-ppu-dw-pack-sweep/README.md) | [连续、独立和显式拼接](experiments/02.57-ppu-dw-pack-sweep/scripts/shared.py) | [两次独立构建](experiments/02.57-ppu-dw-pack-sweep/data/) | [首个过线 P 从 16 降至 4](experiments/02.57-ppu-dw-pack-sweep/reports/results.md) |
| [02.58 PPU 拼接转折点追踪](experiments/02.58-ppu-pack-sweep-trace/README.md) | [逐核分解](experiments/02.58-ppu-pack-sweep-trace/scripts/trace.py) | [两次独立构建](experiments/02.58-ppu-pack-sweep-trace/data/) | [四投影节约量为何反转](experiments/02.58-ppu-pack-sweep-trace/reports/results.md) |
| [02.59 PPU 上游写列切片](experiments/02.59-ppu-dw-strided-g/README.md) | [BF16 步长与连续输出](experiments/02.59-ppu-dw-strided-g/scripts/bench.cu) | [两次独立构建](experiments/02.59-ppu-dw-strided-g/data/) | [计入生产 G 后的全链时间](experiments/02.59-ppu-dw-strided-g/reports/results.md) |
| [02.60 PPU 列切片逐核追踪](experiments/02.60-ppu-strided-g-trace/README.md) | [上游与归约](experiments/02.60-ppu-strided-g-trace/scripts/trace.py) | [两次独立构建](experiments/02.60-ppu-strided-g-trace/data/) | [64 个小 GEMM 的额外归约](experiments/02.60-ppu-strided-g-trace/reports/results.md) |
| [02.61 PPU 每步拼上游权重](experiments/02.61-ppu-dw-pack-q/README.md) | [上游 Q 重拼代价](experiments/02.61-ppu-dw-pack-q/scripts/weights.py) | [两次独立构建](experiments/02.61-ppu-dw-pack-q/data/) | [16、64 路含重拼仍获益](experiments/02.61-ppu-dw-pack-q/reports/results.md) |
| [02.62 PPU 重拼 Q 核时间](experiments/02.62-ppu-pack-q-trace/README.md) | [重拼和独立归约](experiments/02.62-ppu-pack-q-trace/scripts/trace.py) | [两次独立构建](experiments/02.62-ppu-pack-q-trace/data/) | [四投影拼接开销可能超过节约量](experiments/02.62-ppu-pack-q-trace/reports/results.md) |
| [02.63 PPU 独立输入批量投影](experiments/02.63-ppu-dw-batched-g/README.md) | [批量直写与重排](experiments/02.63-ppu-dw-batched-g/scripts/bench.cu) | [两次独立构建](experiments/02.63-ppu-dw-batched-g/data/) | [直写对逐路 10/12 点过线](experiments/02.63-ppu-dw-batched-g/reports/results.md) |
| [02.64 PPU 批量直写的核时间](experiments/02.64-ppu-batched-g-trace/README.md) | [单核与重排对照](experiments/02.64-ppu-batched-g-trace/scripts/trace.py) | [两次独立构建](experiments/02.64-ppu-batched-g-trace/data/) | [核数与真实重排成本](experiments/02.64-ppu-batched-g-trace/reports/results.md) |
| [02.65 PPU 分散输入指针批量](experiments/02.65-ppu-dw-pointer-g/README.md) | [指针表与堆叠](experiments/02.65-ppu-dw-pointer-g/scripts/bench.cu) | [两次独立构建](experiments/02.65-ppu-dw-pointer-g/data/) | [刷新设备地址和复制输入的开销](experiments/02.65-ppu-dw-pointer-g/reports/results.md) |
| [02.66 PPU 指针批量逐核追踪](experiments/02.66-ppu-pointer-g-trace/README.md) | [重传地址与堆叠](experiments/02.66-ppu-pointer-g-trace/scripts/trace.py) | [两次独立构建](experiments/02.66-ppu-pointer-g-trace/data/) | [单核未必比四次更快](experiments/02.66-ppu-pointer-g-trace/reports/results.md) |
| [02.67 PPU 不等宽投影分组](experiments/02.67-ppu-dw-width-groups/README.md) | [同宽合批与单支直写](experiments/02.67-ppu-dw-width-groups/scripts/bench.cu) | [两次独立构建](experiments/02.67-ppu-dw-width-groups/data/) | [33 分支过线与 BF16 舍入复算](experiments/02.67-ppu-dw-width-groups/reports/results.md) |
| [02.68 PPU 不等宽分组核实测](experiments/02.68-ppu-width-groups-trace/README.md) | [按宽度与签名拆解](experiments/02.68-ppu-width-groups-trace/scripts/trace.py) | [两次独立构建](experiments/02.68-ppu-width-groups-trace/data/) | [合批后仍可能有独立归约](experiments/02.68-ppu-width-groups-trace/reports/results.md) |

</details>

</details>

<details>
<summary><strong>03　梯度裁剪与优化器</strong>　·　54 课</summary>

<details>
<summary>范数、广播与全局裁剪　·　02.45–02.52</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.45 PPU 梯度范数和定比缩放](experiments/02.45-ppu-dw-norm/README.md) | [合并归约首遍与副本写出](experiments/02.45-ppu-dw-norm/scripts/bench.cu) | [两次独立构建](experiments/02.45-ppu-dw-norm/data/) | [同一 GEMM 下的两条基线](experiments/02.45-ppu-dw-norm/reports/results.md) |
| [02.46 PPU 梯度范数追踪](experiments/02.46-ppu-norm-trace/README.md) | [框架归约、写出与融合](experiments/02.46-ppu-norm-trace/scripts/trace.py) | [两次独立构建](experiments/02.46-ppu-norm-trace/data/) | [分离基线与融合本身的贡献](experiments/02.46-ppu-norm-trace/reports/results.md) |
| [02.47 PPU 按本张量范数裁剪副本](experiments/02.47-ppu-dw-clip/README.md) | [动态比例与向量输出](experiments/02.47-ppu-dw-clip/scripts/bench.cu) | [两次独立构建](experiments/02.47-ppu-dw-clip/data/) | [归约内计算系数节省约 10～12 μs](experiments/02.47-ppu-dw-clip/reports/results.md) |
| [02.48 PPU 裁剪系数追踪](experiments/02.48-ppu-clip-trace/README.md) | [四个标量内核与写出](experiments/02.48-ppu-clip-trace/scripts/trace.py) | [两次独立构建](experiments/02.48-ppu-clip-trace/data/) | [尺寸变化下的固定开销](experiments/02.48-ppu-clip-trace/reports/results.md) |
| [02.49 PPU 裁剪系数广播](experiments/02.49-ppu-dw-broadcast/README.md) | [仅替换末尾写出](experiments/02.49-ppu-dw-broadcast/scripts/output.py) | [两次独立构建](experiments/02.49-ppu-dw-broadcast/data/) | [同一范数与系数下比较三种写法](experiments/02.49-ppu-dw-broadcast/reports/results.md) |
| [02.50 PPU 广播乘法归因](experiments/02.50-ppu-broadcast-trace/README.md) | [追踪实际转换路径](experiments/02.50-ppu-broadcast-trace/scripts/trace.py) | [两次独立构建](experiments/02.50-ppu-broadcast-trace/data/) | [最后一步解释绝大部分差额](experiments/02.50-ppu-broadcast-trace/reports/results.md) |
| [02.51 PPU 多梯度联合裁剪](experiments/02.51-ppu-dw-global-clip/README.md) | [逐张量、设备指针表与预分配](experiments/02.51-ppu-dw-global-clip/scripts/multi.py) | [两次独立构建](experiments/02.51-ppu-dw-global-clip/data/) | [64 个投影共用一个缩放系数](experiments/02.51-ppu-dw-global-clip/reports/results.md) |
| [02.52 PPU 多梯度裁剪追踪](experiments/02.52-ppu-global-trace/README.md) | [逐项拆解 197 与 3 个内核](experiments/02.52-ppu-global-trace/scripts/trace.py) | [两次独立构建](experiments/02.52-ppu-global-trace/data/) | [独立地址表写出仍较慢](experiments/02.52-ppu-global-trace/reports/results.md) |

</details>

<details>
<summary>裁剪精度、向量化与就地更新　·　02.69–02.80</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.69 PPU 两级裁剪精度](experiments/02.69-ppu-dw-clip-precision/README.md) | [末级与两级 FP64 对照](experiments/02.69-ppu-dw-clip-precision/scripts/bench.cu) | [两次独立构建](experiments/02.69-ppu-dw-clip-precision/data/) | [复验 6797 和 6 处舍入差异](experiments/02.69-ppu-dw-clip-precision/reports/results.md) |
| [02.70 PPU 裁剪精度核时间](experiments/02.70-ppu-clip-precision-trace/README.md) | [归约分级与写出](experiments/02.70-ppu-clip-precision-trace/scripts/trace.py) | [两次独立构建](experiments/02.70-ppu-clip-precision-trace/data/) | [额外开销的主要来源](experiments/02.70-ppu-clip-precision-trace/reports/results.md) |
| [02.71 PPU 裁剪压力样本](experiments/02.71-ppu-clip-stress/README.md) | [排列与乘积舍入](experiments/02.71-ppu-clip-stress/scripts/bench.cu) | [两次独立构建](experiments/02.71-ppu-clip-stress/data/) | [两级求和后仍有写出差异](experiments/02.71-ppu-clip-stress/reports/results.md) |
| [02.72 PPU 单次舍入核时间](experiments/02.72-ppu-clip-stress-trace/README.md) | [同精度归约与写出](experiments/02.72-ppu-clip-stress-trace/scripts/trace.py) | [两次独立构建](experiments/02.72-ppu-clip-stress-trace/data/) | [额外开销来自副本转换](experiments/02.72-ppu-clip-stress-trace/reports/results.md) |
| [02.73 PPU 单次舍入优化](experiments/02.73-ppu-clip-single-round/README.md) | [打包与中点检查](experiments/02.73-ppu-clip-single-round/scripts/bench.cu) | [两次独立构建](experiments/02.73-ppu-clip-single-round/data/) | [稀少边界加速和密集中点退化](experiments/02.73-ppu-clip-single-round/reports/results.md) |
| [02.74 PPU 中点修正逐核对照](experiments/02.74-ppu-clip-single-round-trace/README.md) | [固定归约看写出](experiments/02.74-ppu-clip-single-round-trace/scripts/trace.py) | [两次独立构建](experiments/02.74-ppu-clip-single-round-trace/data/) | [候选密度和写出时间](experiments/02.74-ppu-clip-single-round-trace/reports/results.md) |
| [02.75 PPU 写出向量宽度](experiments/02.75-ppu-clip-vector/README.md) | [每线程 4、8、16 项](experiments/02.75-ppu-clip-vector/scripts/bench.cu) | [两次独立构建](experiments/02.75-ppu-clip-vector/data/) | [同场原始参考与单次舍入开销](experiments/02.75-ppu-clip-vector/reports/results.md) |
| [02.76 PPU 转换工作量逐核复验](experiments/02.76-ppu-clip-vector-trace/README.md) | [验证不同写出网格](experiments/02.76-ppu-clip-vector-trace/scripts/trace.py) | [两次独立构建](experiments/02.76-ppu-clip-vector-trace/data/) | [每线程十六项的退化定位](experiments/02.76-ppu-clip-vector-trace/reports/results.md) |
| [02.77 PPU 原地梯度裁剪](experiments/02.77-ppu-clip-inplace/README.md) | [PyTorch 与双输出对照](experiments/02.77-ppu-clip-inplace/scripts/bench.cu) | [两次独立构建](experiments/02.77-ppu-clip-inplace/data/) | [原地 FP32 和 BF16 副本](experiments/02.77-ppu-clip-inplace/reports/results.md) |
| [02.78 PPU 原地双写逐核分解](experiments/02.78-ppu-clip-inplace-trace/README.md) | [归约与缩放追踪](experiments/02.78-ppu-clip-inplace-trace/scripts/trace.py) | [两次独立构建](experiments/02.78-ppu-clip-inplace-trace/data/) | [双写节约量及框架路径](experiments/02.78-ppu-clip-inplace-trace/reports/results.md) |
| [02.79 PPU 单参数梯度裁剪](experiments/02.79-ppu-clip-foreach/README.md) | [默认与显式 foreach](experiments/02.79-ppu-clip-foreach/scripts/shared.py) | [两次独立构建](experiments/02.79-ppu-clip-foreach/data/) | [单张量的开关收益](experiments/02.79-ppu-clip-foreach/reports/results.md) |
| [02.80 PPU 单张量 foreach 追踪](experiments/02.80-ppu-clip-foreach-trace/README.md) | [逐核时间](experiments/02.80-ppu-clip-foreach-trace/scripts/trace.py) | [两次独立构建](experiments/02.80-ppu-clip-foreach-trace/data/) | [关闭后归约快而缩放慢](experiments/02.80-ppu-clip-foreach-trace/reports/results.md) |

</details>

<details>
<summary>视图、分散写回与融合裁剪　·　02.81–02.90</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.81 PPU 多参数梯度裁剪](experiments/02.81-ppu-clip-views/README.md) | [列表与连续缓冲](experiments/02.81-ppu-clip-views/scripts/views.py) | [两次独立构建](experiments/02.81-ppu-clip-views/data/) | [4 到 16 个视图间反转](experiments/02.81-ppu-clip-views/reports/results.md) |
| [02.82 PPU 多参数裁剪追踪](experiments/02.82-ppu-clip-views-trace/README.md) | [逐核时间](experiments/02.82-ppu-clip-views-trace/scripts/trace.py) | [两次独立构建](experiments/02.82-ppu-clip-views-trace/data/) | [256 参数关闭后 520 个事件](experiments/02.82-ppu-clip-views-trace/reports/results.md) |
| [02.83 PPU 单梯度混合路径](experiments/02.83-ppu-clip-hybrid/README.md) | [普通归约和多张量乘法](experiments/02.83-ppu-clip-hybrid/scripts/shared.py) | [两次独立构建](experiments/02.83-ppu-clip-hybrid/data/) | [32 到 64 MiB 间发生反转](experiments/02.83-ppu-clip-hybrid/reports/results.md) |
| [02.84 PPU 混合路径追踪](experiments/02.84-ppu-clip-hybrid-trace/README.md) | [分尺寸核时间](experiments/02.84-ppu-clip-hybrid-trace/scripts/trace.py) | [两次独立构建](experiments/02.84-ppu-clip-hybrid-trace/data/) | [32 到 128 MiB 缩放差值与全链相符](experiments/02.84-ppu-clip-hybrid-trace/reports/results.md) |
| [02.85 PPU 分散梯度裁剪](experiments/02.85-ppu-clip-scatter/README.md) | [直接访问与打包](experiments/02.85-ppu-clip-scatter/scripts/scatter.py) | [两次独立构建](experiments/02.85-ppu-clip-scatter/data/) | [去除打包约快两倍](experiments/02.85-ppu-clip-scatter/reports/results.md) |
| [02.86 PPU 分散裁剪追踪](experiments/02.86-ppu-clip-scatter-trace/README.md) | [逐核时间](experiments/02.86-ppu-clip-scatter-trace/scripts/trace.py) | [两次独立构建](experiments/02.86-ppu-clip-scatter-trace/data/) | [打包拆回合计约 127 μs](experiments/02.86-ppu-clip-scatter-trace/reports/results.md) |
| [02.87 PPU 梯度地址轮换](experiments/02.87-ppu-clip-refresh/README.md) | [缓存与重建](experiments/02.87-ppu-clip-refresh/scripts/refresh.py) | [两次独立构建](experiments/02.87-ppu-clip-refresh/data/) | [256 参数逐个核对增加约 24 μs](experiments/02.87-ppu-clip-refresh/reports/results.md) |
| [02.88 PPU 地址重建追踪](experiments/02.88-ppu-clip-refresh-trace/README.md) | [传输与展开](experiments/02.88-ppu-clip-refresh-trace/scripts/trace.py) | [两次独立构建](experiments/02.88-ppu-clip-refresh-trace/data/) | [64 参数额外设备工作约 3 μs](experiments/02.88-ppu-clip-refresh-trace/reports/results.md) |
| [02.89 PPU 裁剪与 AdamW](experiments/02.89-ppu-clip-adamw/README.md) | [同状态单步更新](experiments/02.89-ppu-clip-adamw/scripts/adam.py) | [两次独立构建](experiments/02.89-ppu-clip-adamw/data/) | [融合本身节约约 31 μs](experiments/02.89-ppu-clip-adamw/reports/results.md) |
| [02.90 PPU AdamW 分段](experiments/02.90-ppu-clip-adamw-trace/README.md) | [归约、缩放、更新](experiments/02.90-ppu-clip-adamw-trace/scripts/trace.py) | [两次独立构建](experiments/02.90-ppu-clip-adamw-trace/data/) | [取消缩放后更新核多约 18 μs](experiments/02.90-ppu-clip-adamw-trace/reports/results.md) |

</details>

<details>
<summary>AdamW 权重、数值漂移与训练步　·　02.91–02.100</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.91 PPU AdamW 权重副本](experiments/02.91-ppu-adamw-weight-copy/README.md) | [融合与独立转换](experiments/02.91-ppu-adamw-weight-copy/scripts/weights.py) | [两次独立构建](experiments/02.91-ppu-adamw-weight-copy/data/) | [全链再快约 10%](experiments/02.91-ppu-adamw-weight-copy/reports/results.md) |
| [02.92 PPU 权重副本分段](experiments/02.92-ppu-adamw-weight-copy-trace/README.md) | [更新与副本](experiments/02.92-ppu-adamw-weight-copy-trace/scripts/trace.py) | [两次独立构建](experiments/02.92-ppu-adamw-weight-copy-trace/data/) | [更新多约 12 μs，省去约 48 μs 转换](experiments/02.92-ppu-adamw-weight-copy-trace/reports/results.md) |
| [02.93 PPU AdamW 多步精度](experiments/02.93-ppu-adamw-drift/README.md) | [双因素对照](experiments/02.93-ppu-adamw-drift/scripts/drift.py) | [两次独立构建](experiments/02.93-ppu-adamw-drift/data/) | [终点误差缩小 13.8～18.2 倍](experiments/02.93-ppu-adamw-drift/reports/results.md) |
| [02.94 PPU AdamW 序列追踪](experiments/02.94-ppu-adamw-drift-trace/README.md) | [128 步追踪](experiments/02.94-ppu-adamw-drift-trace/scripts/trace.py) | [两次独立构建](experiments/02.94-ppu-adamw-drift-trace/data/) | [自定义路径 15 组偏差超限](experiments/02.94-ppu-adamw-drift-trace/reports/results.md) |
| [02.95 PPU 偏差校正优化](experiments/02.95-ppu-adamw-coeff/README.md) | [合并与查表](experiments/02.95-ppu-adamw-coeff/scripts/sequence.py) | [两次独立构建](experiments/02.95-ppu-adamw-coeff/data/) | [保留精度且每步省约 3.37 μs](experiments/02.95-ppu-adamw-coeff/reports/results.md) |
| [02.96 PPU 校正合并追踪](experiments/02.96-ppu-adamw-coeff-trace/README.md) | [核序列](experiments/02.96-ppu-adamw-coeff-trace/scripts/trace.py) | [两次独立构建](experiments/02.96-ppu-adamw-coeff-trace/data/) | [每步从五次发射降到四次](experiments/02.96-ppu-adamw-coeff-trace/reports/results.md) |
| [02.97 PPU 大矩阵更新](experiments/02.97-ppu-adamw-large/README.md) | [校正路径对照](experiments/02.97-ppu-adamw-large/scripts/large.py) | [两次独立构建](experiments/02.97-ppu-adamw-large/data/) | [精度改善，速度差未过门槛](experiments/02.97-ppu-adamw-large/reports/results.md) |
| [02.98 PPU 大矩阵校正追踪](experiments/02.98-ppu-adamw-large-trace/README.md) | [核时间](experiments/02.98-ppu-adamw-large-trace/scripts/trace.py) | [两次独立构建](experiments/02.98-ppu-adamw-large-trace/data/) | [节约约 4 μs，占全链约 1%](experiments/02.98-ppu-adamw-large-trace/reports/results.md) |
| [02.99 PPU 线性回归闭环](experiments/02.99-ppu-adamw-train/README.md) | [256 步训练](experiments/02.99-ppu-adamw-train/scripts/train.py) | [两次独立构建](experiments/02.99-ppu-adamw-train/data/) | [留出 MSE 降到初始约 1%](experiments/02.99-ppu-adamw-train/reports/results.md) |
| [02.100 PPU 训练闭环追踪](experiments/02.100-ppu-adamw-train-trace/README.md) | [逐步核验](experiments/02.100-ppu-adamw-train-trace/scripts/trace.py) | [两次独立构建](experiments/02.100-ppu-adamw-train-trace/data/) | [每步两次 GEMM，合并后六个事件](experiments/02.100-ppu-adamw-train-trace/reports/results.md) |

</details>

<details>
<summary>AdamW 查表与对照实验　·　02.209–02.216</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.209 完整 dW 的校正表从 256 扩至 769 项，整步提速 5.24%](experiments/02.209-ppu-train-adam-table-full/README.md) | [闭环训练](experiments/02.209-ppu-train-adam-table-full/scripts/variants.py) | [两次独立构建](experiments/02.209-ppu-train-adam-table-full/data/) | [实测与适用范围](experiments/02.209-ppu-train-adam-table-full/reports/results.md) |
| [02.210 第 256 步开始的现算使系数核耗时约翻倍](experiments/02.210-ppu-train-adam-table-full-trace/README.md) | [逐步追踪](experiments/02.210-ppu-train-adam-table-full-trace/scripts/trace.py) | [两次独立构建](experiments/02.210-ppu-train-adam-table-full-trace/data/) | [实测与适用范围](experiments/02.210-ppu-train-adam-table-full-trace/reports/results.md) |
| [02.211 全双行回补下扩至 1024 项仍提速 5.49%](experiments/02.211-ppu-train-adam-table-pair/README.md) | [闭环训练](experiments/02.211-ppu-train-adam-table-pair/scripts/variants.py) | [两次独立构建](experiments/02.211-ppu-train-adam-table-pair/data/) | [实测与适用范围](experiments/02.211-ppu-train-adam-table-pair/reports/results.md) |
| [02.212 表长 768 只差一项，末步仍触发双精现算](experiments/02.212-ppu-train-adam-table-pair-trace/README.md) | [逐步追踪](experiments/02.212-ppu-train-adam-table-pair-trace/scripts/trace.py) | [两次独立构建](experiments/02.212-ppu-train-adam-table-pair-trace/data/) | [实测与适用范围](experiments/02.212-ppu-train-adam-table-pair-trace/reports/results.md) |
| [02.213 双行回补和扩表同时使用，整步达到 1.1355 倍](experiments/02.213-ppu-train-adam-pair-factor/README.md) | [闭环训练](experiments/02.213-ppu-train-adam-pair-factor/scripts/variants.py) | [两次独立构建](experiments/02.213-ppu-train-adam-pair-factor/data/) | [实测与适用范围](experiments/02.213-ppu-train-adam-pair-factor/reports/results.md) |
| [02.214 联合方案去掉 dW 后续归约并消除第 256 步耗时上升](experiments/02.214-ppu-train-adam-pair-factor-trace/README.md) | [逐步追踪](experiments/02.214-ppu-train-adam-pair-factor-trace/scripts/trace.py) | [两次独立构建](experiments/02.214-ppu-train-adam-pair-factor-trace/data/) | [实测与适用范围](experiments/02.214-ppu-train-adam-pair-factor-trace/reports/results.md) |
| [02.215 倒序复验组合提速 14.27%，两项收益接近相加](experiments/02.215-ppu-train-adam-pair-reverse/README.md) | [闭环训练](experiments/02.215-ppu-train-adam-pair-reverse/scripts/variants.py) | [两次独立构建](experiments/02.215-ppu-train-adam-pair-reverse/data/) | [实测与适用范围](experiments/02.215-ppu-train-adam-pair-reverse/reports/results.md) |
| [02.216 反转配置后校正回退与 dW 归约结论一致](experiments/02.216-ppu-train-adam-pair-reverse-trace/README.md) | [逐步追踪](experiments/02.216-ppu-train-adam-pair-reverse-trace/scripts/trace.py) | [两次独立构建](experiments/02.216-ppu-train-adam-pair-reverse-trace/data/) | [实测与适用范围](experiments/02.216-ppu-train-adam-pair-reverse-trace/reports/results.md) |

</details>

<details>
<summary>分布式优化器、状态分片与数值反馈　·　02.328–02.333</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.328 把 AdamW 的两份矩分到各卡](experiments/02.328-adamw-ownership/README.md) | [脚本](experiments/02.328-adamw-ownership/scripts/) | [采样](experiments/02.328-adamw-ownership/data/) | [结果](experiments/02.328-adamw-ownership/reports/summary.csv) |
| [02.329 分片更新需要完整的归约梯度吗？](experiments/02.329-flat-optimizer/README.md) | [脚本](experiments/02.329-flat-optimizer/scripts/) | [采样](experiments/02.329-flat-optimizer/data/) | [结果](experiments/02.329-flat-optimizer/reports/summary.csv) |
| [02.330 换了 AdamW 实现，分片还会更快吗？](experiments/02.330-adamw-baseline/README.md) | [脚本](experiments/02.330-adamw-baseline/scripts/) | [采样](experiments/02.330-adamw-baseline/data/) | [结果](experiments/02.330-adamw-baseline/reports/summary.csv) |
| [02.331 AdamW 内核少了，更新一定更快吗？](experiments/02.331-adamw-kernels/README.md) | [脚本](experiments/02.331-adamw-kernels/scripts/) | [采样](experiments/02.331-adamw-kernels/data/) | [结果](experiments/02.331-adamw-kernels/reports/summary.csv) |
| [02.332 是分片改变了训练轨迹，还是 AdamW 的实现？](experiments/02.332-adamw-drift/README.md) | [脚本](experiments/02.332-adamw-drift/scripts/) | [采样](experiments/02.332-adamw-drift/data/) | [结果](experiments/02.332-adamw-drift/reports/summary.csv) |
| [02.333 不让优化器看到自己的梯度，误差还会放大吗？](experiments/02.333-adamw-feedback/README.md) | [脚本](experiments/02.333-adamw-feedback/scripts/) | [采样](experiments/02.333-adamw-feedback/data/) | [结果](experiments/02.333-adamw-feedback/reports/summary.csv) |

</details>

</details>

<details>
<summary><strong>04　单卡训练与计算图</strong>　·　140 课</summary>

<details>
<summary>训练步基线、图重放与矩阵乘实现　·　02.101–02.116</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.101 PPU 训练基线复核](experiments/02.101-ppu-train-baselines/README.md) | [同窗双计时](experiments/02.101-ppu-train-baselines/scripts/baselines.py) | [两次独立构建](experiments/02.101-ppu-train-baselines/data/) | [最快框架后处理与合并路径相差 6.26 倍](experiments/02.101-ppu-train-baselines/reports/results.md) |
| [02.102 PPU 框架训练追踪](experiments/02.102-ppu-train-baselines-trace/README.md) | [逐步核序列](experiments/02.102-ppu-train-baselines-trace/scripts/trace.py) | [两次独立构建](experiments/02.102-ppu-train-baselines-trace/data/) | [相同 9 个事件，时间相差逾六倍](experiments/02.102-ppu-train-baselines-trace/reports/results.md) |
| [02.103 PPU 冻结梯度后处理](experiments/02.103-ppu-train-stages/README.md) | [同输入重放](experiments/02.103-ppu-train-stages/scripts/stage.py) | [两次独立构建](experiments/02.103-ppu-train-stages/data/) | [框架张量算式 108.08 μs，combo 11.61 μs](experiments/02.103-ppu-train-stages/reports/results.md) |
| [02.104 PPU 冻结梯度追踪](experiments/02.104-ppu-train-stages-trace/README.md) | [逐步复制检查](experiments/02.104-ppu-train-stages-trace/scripts/trace.py) | [两次独立构建](experiments/02.104-ppu-train-stages-trace/data/) | [4608 次恢复均为 512 KiB](experiments/02.104-ppu-train-stages-trace/reports/results.md) |
| [02.105 PPU 训练图重放](experiments/02.105-ppu-train-graph/README.md) | [非默认流捕获](experiments/02.105-ppu-train-graph/scripts/graph.py) | [两次独立构建](experiments/02.105-ppu-train-graph/data/) | [tensor 1.335×，combo 未过门槛](experiments/02.105-ppu-train-graph/reports/results.md) |
| [02.106 PPU 训练图追踪](experiments/02.106-ppu-train-graph-trace/README.md) | [逐步核验](experiments/02.106-ppu-train-graph-trace/scripts/trace.py) | [两次独立构建](experiments/02.106-ppu-train-graph-trace/data/) | [图重放后设备事件数不变](experiments/02.106-ppu-train-graph-trace/reports/results.md) |
| [02.107 PPU 前向残差](experiments/02.107-ppu-train-residual/README.md) | [逐步与图对照](experiments/02.107-ppu-train-residual/scripts/residual.py) | [两次独立构建](experiments/02.107-ppu-train-residual/data/) | [残差误差下降，速度未过门槛](experiments/02.107-ppu-train-residual/reports/results.md) |
| [02.108 PPU 残差追踪](experiments/02.108-ppu-train-residual-trace/README.md) | [核验复制大小](experiments/02.108-ppu-train-residual-trace/scripts/trace.py) | [两次独立构建](experiments/02.108-ppu-train-residual-trace/data/) | [addmm 每步仍为 6 个事件](experiments/02.108-ppu-train-residual-trace/reports/results.md) |
| [02.109 PPU 独立 C/D 残差](experiments/02.109-ppu-train-lt/README.md) | [Lt 直接读标签](experiments/02.109-ppu-train-lt/scripts/direct.py) | [两次独立构建](experiments/02.109-ppu-train-lt/data/) | [逐步和图均提速约 1.086×](experiments/02.109-ppu-train-lt/reports/results.md) |
| [02.110 PPU 独立 C/D 追踪](experiments/02.110-ppu-train-lt-trace/README.md) | [核验 Lt 前向](experiments/02.110-ppu-train-lt-trace/scripts/trace.py) | [两次独立构建](experiments/02.110-ppu-train-lt-trace/data/) | [每步 6 个事件降到 5 个](experiments/02.110-ppu-train-lt-trace/reports/results.md) |
| [02.111 PPU 独立 C/D 迁移](experiments/02.111-ppu-train-lt-tokens/README.md) | [四种行数](experiments/02.111-ppu-train-lt-tokens/scripts/scaled.py) | [两次独立构建](experiments/02.111-ppu-train-lt-tokens/data/) | [逐步和图均提升 1.057～1.088×](experiments/02.111-ppu-train-lt-tokens/reports/results.md) |
| [02.112 PPU 行数迁移追踪](experiments/02.112-ppu-train-lt-tokens-trace/README.md) | [归约和复制](experiments/02.112-ppu-train-lt-tokens-trace/scripts/trace.py) | [两次独立构建](experiments/02.112-ppu-train-lt-tokens-trace/data/) | [512 行多一次前向归约](experiments/02.112-ppu-train-lt-tokens-trace/reports/results.md) |
| [02.113 PPU 大矩阵闭环](experiments/02.113-ppu-train-lt-wide/README.md) | [前向与反向](experiments/02.113-ppu-train-lt-wide/scripts/wide.py) | [两次独立构建](experiments/02.113-ppu-train-lt-wide/data/) | [Lt 整步时间比未过 1.03](experiments/02.113-ppu-train-lt-wide/reports/results.md) |
| [02.114 PPU 大矩阵更新追踪](experiments/02.114-ppu-train-lt-wide-trace/README.md) | [逐步网格核验](experiments/02.114-ppu-train-lt-wide-trace/scripts/trace.py) | [两次独立构建](experiments/02.114-ppu-train-lt-wide-trace/data/) | [更新占 Lt 图跨度约 51% 至 61%](experiments/02.114-ppu-train-lt-wide-trace/reports/results.md) |
| [02.115 PPU 梯度最后一次使用](experiments/02.115-ppu-train-dw-store/README.md) | [寄存器裁剪](experiments/02.115-ppu-train-dw-store/scripts/publish.py) | [两次独立构建](experiments/02.115-ppu-train-dw-store/data/) | [省略写回节省约 24～26 μs](experiments/02.115-ppu-train-dw-store/reports/results.md) |
| [02.116 PPU 梯度写回追踪](experiments/02.116-ppu-train-dw-store-trace/README.md) | [逐核对照](experiments/02.116-ppu-train-dw-store-trace/scripts/trace.py) | [两次独立构建](experiments/02.116-ppu-train-dw-store-trace/data/) | [同核数下更新约省 22.7 μs](experiments/02.116-ppu-train-dw-store-trace/reports/results.md) |

</details>

<details>
<summary>精度反馈、学习率、填充与打包　·　02.117–02.134</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.117 PPU 残差闭环反馈](experiments/02.117-ppu-train-rounding-feedback/README.md) | [配对与独立训练](experiments/02.117-ppu-train-rounding-feedback/scripts/feedback.py) | [两次独立构建](experiments/02.117-ppu-train-rounding-feedback/data/) | [局部误差与留出损失不成比例](experiments/02.117-ppu-train-rounding-feedback/reports/results.md) |
| [02.118 PPU 反馈追踪](experiments/02.118-ppu-train-rounding-feedback-trace/README.md) | [完整 768 步检查](experiments/02.118-ppu-train-rounding-feedback-trace/scripts/trace.py) | [两次独立构建](experiments/02.118-ppu-train-rounding-feedback-trace/data/) | [9216 步均核验显式残差差异](experiments/02.118-ppu-train-rounding-feedback-trace/reports/results.md) |
| [02.119 PPU Lt 候选对照](experiments/02.119-ppu-train-lt-rank/README.md) | [候选序号与输出](experiments/02.119-ppu-train-lt-rank/scripts/ranked.py) | [两次独立构建](experiments/02.119-ppu-train-lt-rank/data/) | [两次查询候选耗时接近](experiments/02.119-ppu-train-lt-rank/reports/results.md) |
| [02.120 PPU 候选追踪](experiments/02.120-ppu-train-lt-rank-trace/README.md) | [检查网格和核名](experiments/02.120-ppu-train-lt-rank-trace/scripts/trace.py) | [两次独立构建](experiments/02.120-ppu-train-lt-rank-trace/data/) | [同形状的可见配置相同](experiments/02.120-ppu-train-lt-rank-trace/reports/results.md) |
| [02.121 PPU 固定教师](experiments/02.121-ppu-train-teacher/README.md) | [量化项与交叉项](experiments/02.121-ppu-train-teacher/scripts/condition.py) | [两次独立构建](experiments/02.121-ppu-train-teacher/data/) | [512 行的留出比值方向仍不同](experiments/02.121-ppu-train-teacher/reports/results.md) |
| [02.122 PPU 教师控制追踪](experiments/02.122-ppu-train-teacher-trace/README.md) | [核序列控制](experiments/02.122-ppu-train-teacher-trace/scripts/trace.py) | [两次独立构建](experiments/02.122-ppu-train-teacher-trace/data/) | [固定数据池后核结构不变](experiments/02.122-ppu-train-teacher-trace/reports/results.md) |
| [02.123 PPU 两段学习率](experiments/02.123-ppu-train-lr-drop/README.md) | [图内调整学习率](experiments/02.123-ppu-train-lr-drop/scripts/tail.py) | [两次独立构建](experiments/02.123-ppu-train-lr-drop/data/) | [相同下降时机对不同形状的影响相反](experiments/02.123-ppu-train-lr-drop/reports/results.md) |
| [02.124 PPU 学习率切换追踪](experiments/02.124-ppu-train-lr-drop-trace/README.md) | [核对图内更新](experiments/02.124-ppu-train-lr-drop-trace/scripts/trace.py) | [两次独立构建](experiments/02.124-ppu-train-lr-drop-trace/data/) | [第 257 步未增加事件](experiments/02.124-ppu-train-lr-drop-trace/reports/results.md) |
| [02.125 PPU 静态补零](experiments/02.125-ppu-train-pad/README.md) | [512 个有效行](experiments/02.125-ppu-train-pad/scripts/condition.py) | [两次独立构建](experiments/02.125-ppu-train-pad/data/) | [多算零行后完整训练步提速 4% 至 5%](experiments/02.125-ppu-train-pad/reports/results.md) |
| [02.126 PPU 静态补零追踪](experiments/02.126-ppu-train-pad-trace/README.md) | [核验前向与 dW](experiments/02.126-ppu-train-pad-trace/scripts/trace.py) | [两次独立构建](experiments/02.126-ppu-train-pad-trace/data/) | [补至 1024 行时前向少一次归约](experiments/02.126-ppu-train-pad-trace/reports/results.md) |
| [02.127 两次动态复制耗尽静态补零的收益](experiments/02.127-ppu-train-pack/README.md) | [闭环训练](experiments/02.127-ppu-train-pack/scripts/stage.py) | [两次独立构建](experiments/02.127-ppu-train-pack/data/) | [实测与适用范围](experiments/02.127-ppu-train-pack/reports/results.md) |
| [02.128 逐步确认两次设备内复制](experiments/02.128-ppu-train-pack-trace/README.md) | [逐步追踪](experiments/02.128-ppu-train-pack-trace/scripts/trace.py) | [两次独立构建](experiments/02.128-ppu-train-pack-trace/data/) | [实测与适用范围](experiments/02.128-ppu-train-pack-trace/reports/results.md) |
| [02.129 只多算 32 行已能获得约 15% 加速](experiments/02.129-ppu-train-pad-sweep/README.md) | [闭环训练](experiments/02.129-ppu-train-pad-sweep/scripts/variants.py) | [两次独立构建](experiments/02.129-ppu-train-pad-sweep/data/) | [实测与适用范围](experiments/02.129-ppu-train-pad-sweep/reports/results.md) |
| [02.130 前向少一次归约，分块仍影响速度](experiments/02.130-ppu-train-pad-sweep-trace/README.md) | [逐步追踪](experiments/02.130-ppu-train-pad-sweep-trace/scripts/trace.py) | [两次独立构建](experiments/02.130-ppu-train-pad-sweep-trace/data/) | [实测与适用范围](experiments/02.130-ppu-train-pad-sweep-trace/reports/results.md) |
| [02.131 合并复制后仍需限制反向的行数](experiments/02.131-ppu-train-pack-fused/README.md) | [闭环训练](experiments/02.131-ppu-train-pack-fused/scripts/variants.py) | [两次独立构建](experiments/02.131-ppu-train-pack-fused/data/) | [实测与适用范围](experiments/02.131-ppu-train-pack-fused/reports/results.md) |
| [02.132 一次向量复制和反向网格切换](experiments/02.132-ppu-train-pack-fused-trace/README.md) | [逐步追踪](experiments/02.132-ppu-train-pack-fused-trace/scripts/trace.py) | [两次独立构建](experiments/02.132-ppu-train-pack-fused-trace/data/) | [实测与适用范围](experiments/02.132-ppu-train-pack-fused-trace/reports/results.md) |
| [02.133 544 行下合并输入复制能保住约 7% 净收益](experiments/02.133-ppu-train-pack-small/README.md) | [闭环训练](experiments/02.133-ppu-train-pack-small/scripts/variants.py) | [两次独立构建](experiments/02.133-ppu-train-pack-small/data/) | [实测与适用范围](experiments/02.133-ppu-train-pack-small/reports/results.md) |
| [02.134 核对 544 行的合并复制及反向长度](experiments/02.134-ppu-train-pack-small-trace/README.md) | [逐步追踪](experiments/02.134-ppu-train-pack-small-trace/scripts/trace.py) | [两次独立构建](experiments/02.134-ppu-train-pack-small-trace/data/) | [实测与适用范围](experiments/02.134-ppu-train-pack-small-trace/reports/results.md) |

</details>

<details>
<summary>张量视图、布局与反向边界　·　02.135–02.152</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.135 预补一行就能跨过 512 行的性能拐点](experiments/02.135-ppu-train-pad-edge/README.md) | [闭环训练](experiments/02.135-ppu-train-pad-edge/scripts/variants.py) | [两次独立构建](experiments/02.135-ppu-train-pad-edge/data/) | [实测与适用范围](experiments/02.135-ppu-train-pad-edge/reports/results.md) |
| [02.136 从 512 到 513 行时两次 GEMM 都换网格](experiments/02.136-ppu-train-pad-edge-trace/README.md) | [逐步追踪](experiments/02.136-ppu-train-pad-edge-trace/scripts/trace.py) | [两次独立构建](experiments/02.136-ppu-train-pad-edge-trace/data/) | [实测与适用范围](experiments/02.136-ppu-train-pad-edge-trace/reports/results.md) |
| [02.137 使用相邻批次的合法行，免除每步打包](experiments/02.137-ppu-train-packed-view/README.md) | [闭环训练](experiments/02.137-ppu-train-packed-view/scripts/variants.py) | [两次独立构建](experiments/02.137-ppu-train-packed-view/data/) | [实测与适用范围](experiments/02.137-ppu-train-packed-view/reports/results.md) |
| [02.138 借行的核序列和静态填充一致](experiments/02.138-ppu-train-packed-view-trace/README.md) | [逐步追踪](experiments/02.138-ppu-train-packed-view-trace/scripts/trace.py) | [两次独立构建](experiments/02.138-ppu-train-packed-view-trace/data/) | [实测与适用范围](experiments/02.138-ppu-train-packed-view-trace/reports/results.md) |
| [02.139 加入 dX 计算后借行仍提升约 14%](experiments/02.139-ppu-train-view-dx/README.md) | [闭环训练](experiments/02.139-ppu-train-view-dx/scripts/variants.py) | [两次独立构建](experiments/02.139-ppu-train-view-dx/data/) | [实测与适用范围](experiments/02.139-ppu-train-view-dx/reports/results.md) |
| [02.140 输入梯度保持同一个发射网格](experiments/02.140-ppu-train-view-dx-trace/README.md) | [逐步追踪](experiments/02.140-ppu-train-view-dx-trace/scripts/trace.py) | [两次独立构建](experiments/02.140-ppu-train-view-dx-trace/data/) | [实测与适用范围](experiments/02.140-ppu-train-view-dx-trace/reports/results.md) |
| [02.141 仅借一个有效相邻行即可保留约 14% 收益](experiments/02.141-ppu-train-view-one/README.md) | [闭环训练](experiments/02.141-ppu-train-view-one/scripts/variants.py) | [两次独立构建](experiments/02.141-ppu-train-view-one/data/) | [实测与适用范围](experiments/02.141-ppu-train-view-one/reports/results.md) |
| [02.142 借一行与借 32 行的网格相同](experiments/02.142-ppu-train-view-one-trace/README.md) | [逐步追踪](experiments/02.142-ppu-train-view-one-trace/scripts/trace.py) | [两次独立构建](experiments/02.142-ppu-train-view-one-trace/data/) | [实测与适用范围](experiments/02.142-ppu-train-view-one-trace/reports/results.md) |
| [02.143 保留图内全部输入梯度后仍加速 1.139×](experiments/02.143-ppu-train-view-dx-ring/README.md) | [闭环训练](experiments/02.143-ppu-train-view-dx-ring/scripts/variants.py) | [两次独立构建](experiments/02.143-ppu-train-view-dx-ring/data/) | [实测与适用范围](experiments/02.143-ppu-train-view-dx-ring/reports/results.md) |
| [02.144 八个输出槽位无需附加发射](experiments/02.144-ppu-train-view-dx-ring-trace/README.md) | [逐步追踪](experiments/02.144-ppu-train-view-dx-ring-trace/scripts/trace.py) | [两次独立构建](experiments/02.144-ppu-train-view-dx-ring-trace/data/) | [实测与适用范围](experiments/02.144-ppu-train-view-dx-ring-trace/reports/results.md) |
| [02.145 480～512 行的四个测点借到 513 行均加速](experiments/02.145-ppu-train-view-boundary/README.md) | [闭环训练](experiments/02.145-ppu-train-view-boundary/scripts/sweep_view.py) | [两次独立构建](experiments/02.145-ppu-train-view-boundary/data/) | [实测与适用范围](experiments/02.145-ppu-train-view-boundary/reports/results.md) |
| [02.146 前向归约消失，512 行仍保留 dW 归约](experiments/02.146-ppu-train-view-boundary-trace/README.md) | [逐步追踪](experiments/02.146-ppu-train-view-boundary-trace/scripts/trace.py) | [两次独立构建](experiments/02.146-ppu-train-view-boundary-trace/data/) | [实测与适用范围](experiments/02.146-ppu-train-view-boundary-trace/reports/results.md) |
| [02.147 超过 512 行后再借一行没有稳定收益](experiments/02.147-ppu-train-view-above/README.md) | [闭环训练](experiments/02.147-ppu-train-view-above/scripts/variants.py) | [两次独立构建](experiments/02.147-ppu-train-view-above/data/) | [实测与适用范围](experiments/02.147-ppu-train-view-above/reports/results.md) |
| [02.148 网格增加一个块组但未消除归约](experiments/02.148-ppu-train-view-above-trace/README.md) | [逐步追踪](experiments/02.148-ppu-train-view-above-trace/scripts/trace.py) | [两次独立构建](experiments/02.148-ppu-train-view-above-trace/data/) | [实测与适用范围](experiments/02.148-ppu-train-view-above-trace/reports/results.md) |
| [02.149 256 行没有收益，320 至 448 行四个测点均加速](experiments/02.149-ppu-train-view-lower/README.md) | [闭环训练](experiments/02.149-ppu-train-view-lower/scripts/variants.py) | [两次独立构建](experiments/02.149-ppu-train-view-lower/data/) | [实测与适用范围](experiments/02.149-ppu-train-view-lower/reports/results.md) |
| [02.150 前向是否已有归约比补行数量更能区分这组结果](experiments/02.150-ppu-train-view-lower-trace/README.md) | [逐步追踪](experiments/02.150-ppu-train-view-lower-trace/scripts/trace.py) | [两次独立构建](experiments/02.150-ppu-train-view-lower-trace/data/) | [实测与适用范围](experiments/02.150-ppu-train-view-lower-trace/reports/results.md) |
| [02.151 511 行仍使用无后续归约的 dW](experiments/02.151-ppu-train-view-below/README.md) | [闭环训练](experiments/02.151-ppu-train-view-below/scripts/variants.py) | [两次独立构建](experiments/02.151-ppu-train-view-below/data/) | [实测与适用范围](experiments/02.151-ppu-train-view-below/reports/results.md) |
| [02.152 511 与 512 行之间出现 dW 发射变化](experiments/02.152-ppu-train-view-below-trace/README.md) | [逐步追踪](experiments/02.152-ppu-train-view-below-trace/scripts/trace.py) | [两次独立构建](experiments/02.152-ppu-train-view-below-trace/data/) | [实测与适用范围](experiments/02.152-ppu-train-view-below-trace/reports/results.md) |

</details>

<details>
<summary>权重梯度尾行与迁移边界　·　02.153–02.170</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.153 将第 512 个样本的外积融合进梯度范数核](experiments/02.153-ppu-train-dw-last-row/README.md) | [闭环训练](experiments/02.153-ppu-train-dw-last-row/scripts/variants.py) | [两次独立构建](experiments/02.153-ppu-train-dw-last-row/data/) | [实测与适用范围](experiments/02.153-ppu-train-dw-last-row/reports/results.md) |
| [02.154 缩短矩阵乘法后恢复尾行的两种发射路径](experiments/02.154-ppu-train-dw-last-row-trace/README.md) | [逐步追踪](experiments/02.154-ppu-train-dw-last-row-trace/scripts/trace.py) | [两次独立构建](experiments/02.154-ppu-train-dw-last-row-trace/data/) | [实测与适用范围](experiments/02.154-ppu-train-dw-last-row-trace/reports/results.md) |
| [02.155 前向借一行加反向补一个外积，吞吐提升 31.79%](experiments/02.155-ppu-train-view-factorial/README.md) | [闭环训练](experiments/02.155-ppu-train-view-factorial/scripts/variants.py) | [两次独立构建](experiments/02.155-ppu-train-view-factorial/data/) | [实测与适用范围](experiments/02.155-ppu-train-view-factorial/reports/results.md) |
| [02.156 前向和 dW 各自省去一次后续归约](experiments/02.156-ppu-train-view-factorial-trace/README.md) | [逐步追踪](experiments/02.156-ppu-train-view-factorial-trace/scripts/trace.py) | [两次独立构建](experiments/02.156-ppu-train-view-factorial-trace/data/) | [实测与适用范围](experiments/02.156-ppu-train-view-factorial-trace/reports/results.md) |
| [02.157 从 257 行开始的四个测点均可借行加速](experiments/02.157-ppu-train-view-onset/README.md) | [闭环训练](experiments/02.157-ppu-train-view-onset/scripts/variants.py) | [两次独立构建](experiments/02.157-ppu-train-view-onset/data/) | [实测与适用范围](experiments/02.157-ppu-train-view-onset/reports/results.md) |
| [02.158 有效行从 256 变 257，前向出现后续归约](experiments/02.158-ppu-train-view-onset-trace/README.md) | [逐步追踪](experiments/02.158-ppu-train-view-onset-trace/scripts/trace.py) | [两次独立构建](experiments/02.158-ppu-train-view-onset-trace/data/) | [实测与适用范围](experiments/02.158-ppu-train-view-onset-trace/reports/results.md) |
| [02.159 倒转配置顺序后组合仍加速 1.3226×](experiments/02.159-ppu-train-view-reverse/README.md) | [闭环训练](experiments/02.159-ppu-train-view-reverse/scripts/variants.py) | [两次独立构建](experiments/02.159-ppu-train-view-reverse/data/) | [实测与适用范围](experiments/02.159-ppu-train-view-reverse/reports/results.md) |
| [02.160 倒序复验的两次归约切换保持一致](experiments/02.160-ppu-train-view-reverse-trace/README.md) | [逐步追踪](experiments/02.160-ppu-train-view-reverse-trace/scripts/trace.py) | [两次独立构建](experiments/02.160-ppu-train-view-reverse-trace/data/) | [实测与适用范围](experiments/02.160-ppu-train-view-reverse-trace/reports/results.md) |
| [02.161 有效 513 行时融合两个外积仍加速 1.1501×](experiments/02.161-ppu-train-dw-two-rows/README.md) | [闭环训练](experiments/02.161-ppu-train-dw-two-rows/scripts/variants.py) | [两次独立构建](experiments/02.161-ppu-train-dw-two-rows/data/) | [实测与适用范围](experiments/02.161-ppu-train-dw-two-rows/reports/results.md) |
| [02.162 双外积方案保留短 dW 的单次发射](experiments/02.162-ppu-train-dw-two-rows-trace/README.md) | [逐步追踪](experiments/02.162-ppu-train-dw-two-rows-trace/scripts/trace.py) | [两次独立构建](experiments/02.162-ppu-train-dw-two-rows-trace/data/) | [实测与适用范围](experiments/02.162-ppu-train-dw-two-rows-trace/reports/results.md) |
| [02.163 固定有效 512 行，回补 16 行仍有收益](experiments/02.163-ppu-train-dw-tail-sweep/README.md) | [闭环训练](experiments/02.163-ppu-train-dw-tail-sweep/scripts/variants.py) | [两次独立构建](experiments/02.163-ppu-train-dw-tail-sweep/data/) | [实测与适用范围](experiments/02.163-ppu-train-dw-tail-sweep/reports/results.md) |
| [02.164 局部平方和变慢，dW 仍省去后续归约](experiments/02.164-ppu-train-dw-tail-sweep-trace/README.md) | [逐步追踪](experiments/02.164-ppu-train-dw-tail-sweep-trace/scripts/trace.py) | [两次独立构建](experiments/02.164-ppu-train-dw-tail-sweep-trace/data/) | [实测与适用范围](experiments/02.164-ppu-train-dw-tail-sweep-trace/reports/results.md) |
| [02.165 515、519、527 行采用同一主 GEMM 都可提速](experiments/02.165-ppu-train-dw-tail-transfer/README.md) | [闭环训练](experiments/02.165-ppu-train-dw-tail-transfer/scripts/variants.py) | [两次独立构建](experiments/02.165-ppu-train-dw-tail-transfer/data/) | [实测与适用范围](experiments/02.165-ppu-train-dw-tail-transfer/reports/results.md) |
| [02.166 跨过 512 行后固定短 dW 仍去掉归约](experiments/02.166-ppu-train-dw-tail-transfer-trace/README.md) | [逐步追踪](experiments/02.166-ppu-train-dw-tail-transfer-trace/scripts/trace.py) | [两次独立构建](experiments/02.166-ppu-train-dw-tail-transfer-trace/data/) | [实测与适用范围](experiments/02.166-ppu-train-dw-tail-transfer-trace/reports/results.md) |
| [02.167 固定 512 行时回补 32 行仍达标，48 行失去优势](experiments/02.167-ppu-train-dw-tail-limit/README.md) | [闭环训练](experiments/02.167-ppu-train-dw-tail-limit/scripts/variants.py) | [两次独立构建](experiments/02.167-ppu-train-dw-tail-limit/data/) | [实测与适用范围](experiments/02.167-ppu-train-dw-tail-limit/reports/results.md) |
| [02.168 回补成本上涨时短 dW 仍保持同一网格](experiments/02.168-ppu-train-dw-tail-limit-trace/README.md) | [逐步追踪](experiments/02.168-ppu-train-dw-tail-limit-trace/scripts/trace.py) | [两次独立构建](experiments/02.168-ppu-train-dw-tail-limit-trace/data/) | [实测与适用范围](experiments/02.168-ppu-train-dw-tail-limit-trace/reports/results.md) |
| [02.169 固定 511 行主 GEMM，543 行达标而 559 行未达标](experiments/02.169-ppu-train-dw-tail-transfer-limit/README.md) | [闭环训练](experiments/02.169-ppu-train-dw-tail-transfer-limit/scripts/variants.py) | [两次独立构建](experiments/02.169-ppu-train-dw-tail-transfer-limit/data/) | [实测与适用范围](experiments/02.169-ppu-train-dw-tail-transfer-limit/reports/results.md) |
| [02.170 跨四个形状核查短 dW 的后续归约](experiments/02.170-ppu-train-dw-tail-transfer-limit-trace/README.md) | [逐步追踪](experiments/02.170-ppu-train-dw-tail-transfer-limit-trace/scripts/trace.py) | [两次独立构建](experiments/02.170-ppu-train-dw-tail-transfer-limit-trace/data/) | [实测与适用范围](experiments/02.170-ppu-train-dw-tail-transfer-limit-trace/reports/results.md) |

</details>

<details>
<summary>展开、配对、预取与变长周期　·　02.171–02.188</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.171 回补 48 行时减小展开因子没有恢复 3% 收益](experiments/02.171-ppu-train-dw-tail-unroll/README.md) | [闭环训练](experiments/02.171-ppu-train-dw-tail-unroll/scripts/variants.py) | [两次独立构建](experiments/02.171-ppu-train-dw-tail-unroll/data/) | [实测与适用范围](experiments/02.171-ppu-train-dw-tail-unroll/reports/results.md) |
| [02.172 相同静态寄存器数下两种展开请求的耗时不同](experiments/02.172-ppu-train-dw-tail-unroll-trace/README.md) | [逐步追踪](experiments/02.172-ppu-train-dw-tail-unroll-trace/scripts/trace.py) | [两次独立构建](experiments/02.172-ppu-train-dw-tail-unroll-trace/data/) | [实测与适用范围](experiments/02.172-ppu-train-dw-tail-unroll-trace/reports/results.md) |
| [02.173 两行复用小幅缩短整步，回补 48 行仍未达标](experiments/02.173-ppu-train-dw-tail-pair/README.md) | [闭环训练](experiments/02.173-ppu-train-dw-tail-pair/scripts/variants.py) | [两次独立构建](experiments/02.173-ppu-train-dw-tail-pair/data/) | [实测与适用范围](experiments/02.173-ppu-train-dw-tail-pair/reports/results.md) |
| [02.174 相同 CTA 数下复用输入降低局部核时间](experiments/02.174-ppu-train-dw-tail-pair-trace/README.md) | [逐步追踪](experiments/02.174-ppu-train-dw-tail-pair-trace/scripts/trace.py) | [两次独立构建](experiments/02.174-ppu-train-dw-tail-pair-trace/data/) | [实测与适用范围](experiments/02.174-ppu-train-dw-tail-pair-trace/reports/results.md) |
| [02.175 七点拟合在四个新形状中错判一个 3% 门槛](experiments/02.175-ppu-train-dw-tail-predict/README.md) | [闭环训练](experiments/02.175-ppu-train-dw-tail-predict/scripts/variants.py) | [两次独立构建](experiments/02.175-ppu-train-dw-tail-predict/data/) | [实测与适用范围](experiments/02.175-ppu-train-dw-tail-predict/reports/results.md) |
| [02.176 3% 边界附近保持相同的 dW 网格变化](experiments/02.176-ppu-train-dw-tail-predict-trace/README.md) | [逐步追踪](experiments/02.176-ppu-train-dw-tail-predict-trace/scripts/trace.py) | [两次独立构建](experiments/02.176-ppu-train-dw-tail-predict-trace/data/) | [实测与适用范围](experiments/02.176-ppu-train-dw-tail-predict-trace/reports/results.md) |
| [02.177 显式分组使加载前移，仍慢于完整 dW](experiments/02.177-ppu-train-dw-tail-prefetch/README.md) | [闭环训练](experiments/02.177-ppu-train-dw-tail-prefetch/scripts/variants.py) | [两次独立构建](experiments/02.177-ppu-train-dw-tail-prefetch/data/) | [实测与适用范围](experiments/02.177-ppu-train-dw-tail-prefetch/reports/results.md) |
| [02.178 组宽扩大后局部回补核缩短 1.765 μs](experiments/02.178-ppu-train-dw-tail-prefetch-trace/README.md) | [逐步追踪](experiments/02.178-ppu-train-dw-tail-prefetch-trace/scripts/trace.py) | [两次独立构建](experiments/02.178-ppu-train-dw-tail-prefetch-trace/data/) | [实测与适用范围](experiments/02.178-ppu-train-dw-tail-prefetch-trace/reports/results.md) |
| [02.179 双行复用使三个临界形状达到 3% 收益](experiments/02.179-ppu-train-dw-pair-edge/README.md) | [闭环训练](experiments/02.179-ppu-train-dw-pair-edge/scripts/variants.py) | [两次独立构建](experiments/02.179-ppu-train-dw-pair-edge/data/) | [实测与适用范围](experiments/02.179-ppu-train-dw-pair-edge/reports/results.md) |
| [02.180 相同短 dW 下双行复用减少局部平方和时间](experiments/02.180-ppu-train-dw-pair-edge-trace/README.md) | [逐步追踪](experiments/02.180-ppu-train-dw-pair-edge-trace/scripts/trace.py) | [两次独立构建](experiments/02.180-ppu-train-dw-pair-edge-trace/data/) | [实测与适用范围](experiments/02.180-ppu-train-dw-pair-edge-trace/reports/results.md) |
| [02.181 四个形状倒序复测后门槛判定全部一致](experiments/02.181-ppu-train-dw-pair-edge-reverse/README.md) | [闭环训练](experiments/02.181-ppu-train-dw-pair-edge-reverse/scripts/variants.py) | [两次独立构建](experiments/02.181-ppu-train-dw-pair-edge-reverse/data/) | [实测与适用范围](experiments/02.181-ppu-train-dw-pair-edge-reverse/reports/results.md) |
| [02.182 倒序复测中四种双行回补的局部核均较快](experiments/02.182-ppu-train-dw-pair-edge-reverse-trace/README.md) | [逐步追踪](experiments/02.182-ppu-train-dw-pair-edge-reverse-trace/scripts/trace.py) | [两次独立构建](experiments/02.182-ppu-train-dw-pair-edge-reverse-trace/data/) | [实测与适用范围](experiments/02.182-ppu-train-dw-pair-edge-reverse-trace/reports/results.md) |
| [02.183 八个不同行数共享一条训练轨迹，全部双行回补最快](experiments/02.183-ppu-train-dw-variable-cycle/README.md) | [闭环训练](experiments/02.183-ppu-train-dw-variable-cycle/scripts/variants.py) | [两次独立构建](experiments/02.183-ppu-train-dw-variable-cycle/data/) | [实测与适用范围](experiments/02.183-ppu-train-dw-variable-cycle/reports/results.md) |
| [02.184 按步追踪八种形状的回补和图间空隙](experiments/02.184-ppu-train-dw-variable-cycle-trace/README.md) | [逐步追踪](experiments/02.184-ppu-train-dw-variable-cycle-trace/scripts/trace.py) | [两次独立构建](experiments/02.184-ppu-train-dw-variable-cycle-trace/data/) | [实测与适用范围](experiments/02.184-ppu-train-dw-variable-cycle-trace/reports/results.md) |
| [02.185 每步一图对三种算法的影响都小于 3%](experiments/02.185-ppu-train-dw-cycle-granularity/README.md) | [闭环训练](experiments/02.185-ppu-train-dw-cycle-granularity/scripts/variants.py) | [两次独立构建](experiments/02.185-ppu-train-dw-cycle-granularity/data/) | [实测与适用范围](experiments/02.185-ppu-train-dw-cycle-granularity/reports/results.md) |
| [02.186 逐步重放保留训练步内事件顺序](experiments/02.186-ppu-train-dw-cycle-granularity-trace/README.md) | [逐步追踪](experiments/02.186-ppu-train-dw-cycle-granularity-trace/scripts/trace.py) | [两次独立构建](experiments/02.186-ppu-train-dw-cycle-granularity-trace/data/) | [实测与适用范围](experiments/02.186-ppu-train-dw-cycle-granularity-trace/reports/results.md) |
| [02.187 四步图能缩短部分训练步，三种策略均未超过 3%](experiments/02.187-ppu-train-dw-cycle-width/README.md) | [闭环训练](experiments/02.187-ppu-train-dw-cycle-width/scripts/variants.py) | [两次独立构建](experiments/02.187-ppu-train-dw-cycle-width/data/) | [实测与适用范围](experiments/02.187-ppu-train-dw-cycle-width/reports/results.md) |
| [02.188 固定步序时 48 与 49 事件整图的间隔不同](experiments/02.188-ppu-train-dw-cycle-width-trace/README.md) | [逐步追踪](experiments/02.188-ppu-train-dw-cycle-width-trace/scripts/trace.py) | [两次独立构建](experiments/02.188-ppu-train-dw-cycle-width-trace/data/) | [实测与适用范围](experiments/02.188-ppu-train-dw-cycle-width-trace/reports/results.md) |

</details>

<details>
<summary>图切分、事件、复制与盈亏平衡　·　02.189–02.208</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.189 完整 dW 分成两张图后五个切分点仅相差 0.058 μs](experiments/02.189-ppu-train-dw-graph-cut/README.md) | [闭环训练](experiments/02.189-ppu-train-dw-graph-cut/scripts/variants.py) | [两次独立构建](experiments/02.189-ppu-train-dw-graph-cut/data/) | [实测与适用范围](experiments/02.189-ppu-train-dw-graph-cut/reports/results.md) |
| [02.190 长图含 49 个事件时没有复现异常间隔](experiments/02.190-ppu-train-dw-graph-cut-trace/README.md) | [逐步追踪](experiments/02.190-ppu-train-dw-graph-cut-trace/scripts/trace.py) | [两次独立构建](experiments/02.190-ppu-train-dw-graph-cut-trace/data/) | [实测与适用范围](experiments/02.190-ppu-train-dw-graph-cut-trace/reports/results.md) |
| [02.191 首槽回补后 49 与 48 事件长图的整步比为 1.0003 倍](experiments/02.191-ppu-train-dw-graph-event-edge/README.md) | [闭环训练](experiments/02.191-ppu-train-dw-graph-event-edge/scripts/variants.py) | [两次独立构建](experiments/02.191-ppu-train-dw-graph-event-edge/data/) | [实测与适用范围](experiments/02.191-ppu-train-dw-graph-event-edge/reports/results.md) |
| [02.192 首槽回补让第一步 dW 省去归约](experiments/02.192-ppu-train-dw-graph-event-edge-trace/README.md) | [逐步追踪](experiments/02.192-ppu-train-dw-graph-event-edge-trace/scripts/trace.py) | [两次独立构建](experiments/02.192-ppu-train-dw-graph-event-edge-trace/data/) | [实测与适用范围](experiments/02.192-ppu-train-dw-graph-event-edge-trace/reports/results.md) |
| [02.193 末槽回补时缩短长图反而多用 0.047 μs](experiments/02.193-ppu-train-dw-graph-event-reverse/README.md) | [闭环训练](experiments/02.193-ppu-train-dw-graph-event-reverse/scripts/variants.py) | [两次独立构建](experiments/02.193-ppu-train-dw-graph-event-reverse/data/) | [实测与适用范围](experiments/02.193-ppu-train-dw-graph-event-reverse/reports/results.md) |
| [02.194 末槽回补时两种长图结束后的空隙接近](experiments/02.194-ppu-train-dw-graph-event-reverse-trace/README.md) | [逐步追踪](experiments/02.194-ppu-train-dw-graph-event-reverse-trace/scripts/trace.py) | [两次独立构建](experiments/02.194-ppu-train-dw-graph-event-reverse-trace/data/) | [实测与适用范围](experiments/02.194-ppu-train-dw-graph-event-reverse-trace/reports/results.md) |
| [02.195 只移动权重更新的图边界，整步比为 1.0006 倍](experiments/02.195-ppu-train-dw-graph-first/README.md) | [闭环训练](experiments/02.195-ppu-train-dw-graph-first/scripts/variants.py) | [两次独立构建](experiments/02.195-ppu-train-dw-graph-first/data/) | [实测与适用范围](experiments/02.195-ppu-train-dw-graph-first/reports/results.md) |
| [02.196 同一 56 事件序列中未观察到 49 事件间隔突变](experiments/02.196-ppu-train-dw-graph-first-trace/README.md) | [逐步追踪](experiments/02.196-ppu-train-dw-graph-first-trace/scripts/trace.py) | [两次独立构建](experiments/02.196-ppu-train-dw-graph-first-trace/data/) | [实测与适用范围](experiments/02.196-ppu-train-dw-graph-first-trace/reports/results.md) |
| [02.197 56 事件训练图用两份实例轮换，整步仅快 2.53%](experiments/02.197-ppu-train-dw-graph-copies-full/README.md) | [闭环训练](experiments/02.197-ppu-train-dw-graph-copies-full/scripts/variants.py) | [两次独立构建](experiments/02.197-ppu-train-dw-graph-copies-full/data/) | [实测与适用范围](experiments/02.197-ppu-train-dw-graph-copies-full/reports/results.md) |
| [02.198 56 事件的图轮换保留完整发射顺序](experiments/02.198-ppu-train-dw-graph-copies-full-trace/README.md) | [逐步追踪](experiments/02.198-ppu-train-dw-graph-copies-full-trace/scripts/trace.py) | [两次独立构建](experiments/02.198-ppu-train-dw-graph-copies-full-trace/data/) | [实测与适用范围](experiments/02.198-ppu-train-dw-graph-copies-full-trace/reports/results.md) |
| [02.199 全双行回补的八步图轮换无稳定收益](experiments/02.199-ppu-train-dw-graph-copies-all/README.md) | [闭环训练](experiments/02.199-ppu-train-dw-graph-copies-all/scripts/variants.py) | [两次独立构建](experiments/02.199-ppu-train-dw-graph-copies-all/data/) | [实测与适用范围](experiments/02.199-ppu-train-dw-graph-copies-all/reports/results.md) |
| [02.200 全双行八步图的 48 个设备事件在轮换中保持不变](experiments/02.200-ppu-train-dw-graph-copies-all-trace/README.md) | [逐步追踪](experiments/02.200-ppu-train-dw-graph-copies-all-trace/scripts/trace.py) | [两次独立构建](experiments/02.200-ppu-train-dw-graph-copies-all-trace/data/) | [实测与适用范围](experiments/02.200-ppu-train-dw-graph-copies-all-trace/reports/results.md) |
| [02.201 49 事件图用四实例轮换只提升 2.65%](experiments/02.201-ppu-train-dw-graph-copies-select/README.md) | [闭环训练](experiments/02.201-ppu-train-dw-graph-copies-select/scripts/variants.py) | [两次独立构建](experiments/02.201-ppu-train-dw-graph-copies-select/data/) | [实测与适用范围](experiments/02.201-ppu-train-dw-graph-copies-select/reports/results.md) |
| [02.202 选择性双行回补轮换时每周期只剩一次 dW 归约](experiments/02.202-ppu-train-dw-graph-copies-select-trace/README.md) | [逐步追踪](experiments/02.202-ppu-train-dw-graph-copies-select-trace/scripts/trace.py) | [两次独立构建](experiments/02.202-ppu-train-dw-graph-copies-select-trace/data/) | [实测与适用范围](experiments/02.202-ppu-train-dw-graph-copies-select-trace/reports/results.md) |
| [02.203 完整 dW 时新建图到 512 步仍未达到提速门槛](experiments/02.203-ppu-train-graph-break-even/README.md) | [闭环训练](experiments/02.203-ppu-train-graph-break-even/scripts/variants.py) | [两次独立构建](experiments/02.203-ppu-train-graph-break-even/data/) | [实测与适用范围](experiments/02.203-ppu-train-graph-break-even/reports/results.md) |
| [02.204 逐步提交与图重放每八步均执行 56 个事件](experiments/02.204-ppu-train-graph-break-even-trace/README.md) | [逐步追踪](experiments/02.204-ppu-train-graph-break-even-trace/scripts/trace.py) | [两次独立构建](experiments/02.204-ppu-train-graph-break-even-trace/data/) | [实测与适用范围](experiments/02.204-ppu-train-graph-break-even-trace/reports/results.md) |
| [02.205 全双行回补时复用图仅 8 和 16 步通过门槛](experiments/02.205-ppu-train-graph-break-even-pair/README.md) | [闭环训练](experiments/02.205-ppu-train-graph-break-even-pair/scripts/variants.py) | [两次独立构建](experiments/02.205-ppu-train-graph-break-even-pair/data/) | [实测与适用范围](experiments/02.205-ppu-train-graph-break-even-pair/reports/results.md) |
| [02.206 逐步提交全回补时追踪明显扰动时延](experiments/02.206-ppu-train-graph-break-even-pair-trace/README.md) | [逐步追踪](experiments/02.206-ppu-train-graph-break-even-pair-trace/scripts/trace.py) | [两次独立构建](experiments/02.206-ppu-train-graph-break-even-pair-trace/data/) | [实测与适用范围](experiments/02.206-ppu-train-graph-break-even-pair-trace/reports/results.md) |
| [02.207 显式捕获缩短准备时间，新图仍未超过直接提交](experiments/02.207-ppu-train-graph-manual-pair/README.md) | [闭环训练](experiments/02.207-ppu-train-graph-manual-pair/scripts/variants.py) | [两次独立构建](experiments/02.207-ppu-train-graph-manual-pair/data/) | [实测与适用范围](experiments/02.207-ppu-train-graph-manual-pair/reports/results.md) |
| [02.208 显式捕获对照的稳态两路径仍各有 48 个事件](experiments/02.208-ppu-train-graph-manual-pair-trace/README.md) | [逐步追踪](experiments/02.208-ppu-train-graph-manual-pair-trace/scripts/trace.py) | [两次独立构建](experiments/02.208-ppu-train-graph-manual-pair-trace/data/) | [实测与适用范围](experiments/02.208-ppu-train-graph-manual-pair-trace/reports/results.md) |

</details>

<details>
<summary>双层网络与长尾形状　·　02.217–02.234</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.217 两层训练共用全局裁剪，扩表是否仍有收益](experiments/02.217-ppu-train-two-layer-table/README.md) | [闭环训练](experiments/02.217-ppu-train-two-layer-table/scripts/variants.py) | [两次独立构建](experiments/02.217-ppu-train-two-layer-table/data/) | [实测与适用范围](experiments/02.217-ppu-train-two-layer-table/reports/results.md) |
| [02.218 两层网络核序与全局裁剪追踪](experiments/02.218-ppu-train-two-layer-table-trace/README.md) | [逐步追踪](experiments/02.218-ppu-train-two-layer-table-trace/scripts/trace.py) | [两次独立构建](experiments/02.218-ppu-train-two-layer-table-trace/data/) | [实测与适用范围](experiments/02.218-ppu-train-two-layer-table-trace/reports/results.md) |
| [02.219 只给第二层 dW 回补，整步能否提速](experiments/02.219-ppu-train-two-layer-dw2/README.md) | [闭环训练](experiments/02.219-ppu-train-two-layer-dw2/scripts/variants.py) | [两次独立构建](experiments/02.219-ppu-train-two-layer-dw2/data/) | [实测与适用范围](experiments/02.219-ppu-train-two-layer-dw2/reports/results.md) |
| [02.220 第二层归约与两份局部范数的代价](experiments/02.220-ppu-train-two-layer-dw2-trace/README.md) | [逐步追踪](experiments/02.220-ppu-train-two-layer-dw2-trace/scripts/trace.py) | [两次独立构建](experiments/02.220-ppu-train-two-layer-dw2-trace/data/) | [实测与适用范围](experiments/02.220-ppu-train-two-layer-dw2-trace/reports/results.md) |
| [02.221 两层同时回补能否省掉两次后续归约](experiments/02.221-ppu-train-two-layer-joint/README.md) | [闭环训练](experiments/02.221-ppu-train-two-layer-joint/scripts/variants.py) | [两次独立构建](experiments/02.221-ppu-train-two-layer-joint/data/) | [实测与适用范围](experiments/02.221-ppu-train-two-layer-joint/reports/results.md) |
| [02.222 两层回补从两次发射合并到一次](experiments/02.222-ppu-train-two-layer-joint-trace/README.md) | [逐步追踪](experiments/02.222-ppu-train-two-layer-joint-trace/scripts/trace.py) | [两次独立构建](experiments/02.222-ppu-train-two-layer-joint-trace/data/) | [实测与适用范围](experiments/02.222-ppu-train-two-layer-joint-trace/reports/results.md) |
| [02.223 第 257 步降学习率能否减小回补轨迹差异](experiments/02.223-ppu-train-two-layer-drop-256/README.md) | [闭环训练](experiments/02.223-ppu-train-two-layer-drop-256/scripts/variants.py) | [两次独立构建](experiments/02.223-ppu-train-two-layer-drop-256/data/) | [实测与适用范围](experiments/02.223-ppu-train-two-layer-drop-256/reports/results.md) |
| [02.224 降学习率下核序与两层梯度网格](experiments/02.224-ppu-train-two-layer-drop-256-trace/README.md) | [逐步追踪](experiments/02.224-ppu-train-two-layer-drop-256-trace/scripts/trace.py) | [两次独立构建](experiments/02.224-ppu-train-two-layer-drop-256-trace/data/) | [实测与适用范围](experiments/02.224-ppu-train-two-layer-drop-256-trace/reports/results.md) |
| [02.225 把衰减延后到第 513 步](experiments/02.225-ppu-train-two-layer-drop-512/README.md) | [闭环训练](experiments/02.225-ppu-train-two-layer-drop-512/scripts/variants.py) | [两次独立构建](experiments/02.225-ppu-train-two-layer-drop-512/data/) | [实测与适用范围](experiments/02.225-ppu-train-two-layer-drop-512/reports/results.md) |
| [02.226 延后衰减时的合并回补追踪](experiments/02.226-ppu-train-two-layer-drop-512-trace/README.md) | [逐步追踪](experiments/02.226-ppu-train-two-layer-drop-512-trace/scripts/trace.py) | [两次独立构建](experiments/02.226-ppu-train-two-layer-drop-512-trace/data/) | [实测与适用范围](experiments/02.226-ppu-train-two-layer-drop-512-trace/reports/results.md) |
| [02.227 用同一个更新核复测固定学习率](experiments/02.227-ppu-train-two-layer-drop-768/README.md) | [闭环训练](experiments/02.227-ppu-train-two-layer-drop-768/scripts/variants.py) | [两次独立构建](experiments/02.227-ppu-train-two-layer-drop-768/data/) | [实测与适用范围](experiments/02.227-ppu-train-two-layer-drop-768/reports/results.md) |
| [02.228 固定学习率下的条件更新核](experiments/02.228-ppu-train-two-layer-drop-768-trace/README.md) | [逐步追踪](experiments/02.228-ppu-train-two-layer-drop-768-trace/scripts/trace.py) | [两次独立构建](experiments/02.228-ppu-train-two-layer-drop-768-trace/data/) | [实测与适用范围](experiments/02.228-ppu-train-two-layer-drop-768-trace/reports/results.md) |
| [02.229 更换教师和初始化复验早期降学习率](experiments/02.229-ppu-train-two-layer-new-seeds/README.md) | [闭环训练](experiments/02.229-ppu-train-two-layer-new-seeds/scripts/variants.py) | [两次独立构建](experiments/02.229-ppu-train-two-layer-new-seeds/data/) | [实测与适用范围](experiments/02.229-ppu-train-two-layer-new-seeds/reports/results.md) |
| [02.230 新教师下回补核序复验](experiments/02.230-ppu-train-two-layer-new-seeds-trace/README.md) | [逐步追踪](experiments/02.230-ppu-train-two-layer-new-seeds-trace/scripts/trace.py) | [两次独立构建](experiments/02.230-ppu-train-two-layer-new-seeds-trace/data/) | [实测与适用范围](experiments/02.230-ppu-train-two-layer-new-seeds-trace/reports/results.md) |
| [02.231 短尾形状的双层联合回补](experiments/02.231-ppu-train-two-layer-small-tail/README.md) | [闭环训练](experiments/02.231-ppu-train-two-layer-small-tail/scripts/variants.py) | [两次独立构建](experiments/02.231-ppu-train-two-layer-small-tail/data/) | [实测与适用范围](experiments/02.231-ppu-train-two-layer-small-tail/reports/results.md) |
| [02.232 短尾区间的回补和归约](experiments/02.232-ppu-train-two-layer-small-tail-trace/README.md) | [逐步追踪](experiments/02.232-ppu-train-two-layer-small-tail-trace/scripts/trace.py) | [两次独立构建](experiments/02.232-ppu-train-two-layer-small-tail-trace/data/) | [实测与适用范围](experiments/02.232-ppu-train-two-layer-small-tail-trace/reports/results.md) |
| [02.233 长尾形状的双层联合回补](experiments/02.233-ppu-train-two-layer-large-tail/README.md) | [闭环训练](experiments/02.233-ppu-train-two-layer-large-tail/scripts/variants.py) | [两次独立构建](experiments/02.233-ppu-train-two-layer-large-tail/data/) | [实测与适用范围](experiments/02.233-ppu-train-two-layer-large-tail/reports/results.md) |
| [02.234 长尾区间回补开销与发射](experiments/02.234-ppu-train-two-layer-large-tail-trace/README.md) | [逐步追踪](experiments/02.234-ppu-train-two-layer-large-tail-trace/scripts/trace.py) | [两次独立构建](experiments/02.234-ppu-train-two-layer-large-tail-trace/data/) | [实测与适用范围](experiments/02.234-ppu-train-two-layer-large-tail-trace/reports/results.md) |

</details>

<details>
<summary>ReLU、掩码与临时空间　·　02.235–02.248</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.235 加入 ReLU 后复验双层回补](experiments/02.235-ppu-train-relu-joint/README.md) | [闭环训练](experiments/02.235-ppu-train-relu-joint/scripts/variants.py) | [两次独立构建](experiments/02.235-ppu-train-relu-joint/data/) | [实测与适用范围](experiments/02.235-ppu-train-relu-joint/reports/results.md) |
| [02.236 拆开激活、反向遮罩与梯度归约](experiments/02.236-ppu-train-relu-joint-trace/README.md) | [逐步追踪](experiments/02.236-ppu-train-relu-joint-trace/scripts/trace.py) | [两次独立构建](experiments/02.236-ppu-train-relu-joint-trace/data/) | [实测与适用范围](experiments/02.236-ppu-train-relu-joint-trace/reports/results.md) |
| [02.237 反向遮罩单核与八元素向量化](experiments/02.237-ppu-train-relu-mask-width/README.md) | [闭环训练](experiments/02.237-ppu-train-relu-mask-width/scripts/variants.py) | [两次独立构建](experiments/02.237-ppu-train-relu-mask-width/data/) | [实测与适用范围](experiments/02.237-ppu-train-relu-mask-width/reports/results.md) |
| [02.238 核对遮罩读写和实际发射次数](experiments/02.238-ppu-train-relu-mask-width-trace/README.md) | [逐步追踪](experiments/02.238-ppu-train-relu-mask-width-trace/scripts/trace.py) | [两次独立构建](experiments/02.238-ppu-train-relu-mask-width-trace/data/) | [实测与适用范围](experiments/02.238-ppu-train-relu-mask-width-trace/reports/results.md) |
| [02.239 框架原生 ReLU 反向与定制核](experiments/02.239-ppu-train-relu-framework/README.md) | [闭环训练](experiments/02.239-ppu-train-relu-framework/scripts/variants.py) | [两次独立构建](experiments/02.239-ppu-train-relu-framework/data/) | [实测与适用范围](experiments/02.239-ppu-train-relu-framework/reports/results.md) |
| [02.240 原生 threshold_backward 的实际发射](experiments/02.240-ppu-train-relu-framework-trace/README.md) | [逐步追踪](experiments/02.240-ppu-train-relu-framework-trace/scripts/trace.py) | [两次独立构建](experiments/02.240-ppu-train-relu-framework-trace/data/) | [实测与适用范围](experiments/02.240-ppu-train-relu-framework-trace/reports/results.md) |
| [02.241 第一层矩阵乘能否直接输出 ReLU](experiments/02.241-ppu-train-relu-lt-forward/README.md) | [闭环训练](experiments/02.241-ppu-train-relu-lt-forward/scripts/variants.py) | [两次独立构建](experiments/02.241-ppu-train-relu-lt-forward/data/) | [实测与适用范围](experiments/02.241-ppu-train-relu-lt-forward/reports/results.md) |
| [02.242 区分 Lt 接口支持与设备融合](experiments/02.242-ppu-train-relu-lt-forward-trace/README.md) | [逐步追踪](experiments/02.242-ppu-train-relu-lt-forward-trace/scripts/trace.py) | [两次独立构建](experiments/02.242-ppu-train-relu-lt-forward-trace/data/) | [实测与适用范围](experiments/02.242-ppu-train-relu-lt-forward-trace/reports/results.md) |
| [02.243 原生反向下的前向融合与双层回补](experiments/02.243-ppu-train-relu-factorial/README.md) | [闭环训练](experiments/02.243-ppu-train-relu-factorial/scripts/variants.py) | [两次独立构建](experiments/02.243-ppu-train-relu-factorial/data/) | [实测与适用范围](experiments/02.243-ppu-train-relu-factorial/reports/results.md) |
| [02.244 四组核序能否分别省去三个事件](experiments/02.244-ppu-train-relu-factorial-trace/README.md) | [逐步追踪](experiments/02.244-ppu-train-relu-factorial-trace/scripts/trace.py) | [两次独立构建](experiments/02.244-ppu-train-relu-factorial-trace/data/) | [实测与适用范围](experiments/02.244-ppu-train-relu-factorial-trace/reports/results.md) |
| [02.245 串行 Lt 能否释放 480 MiB 工作区](experiments/02.245-ppu-train-relu-shared-scratch/README.md) | [闭环训练](experiments/02.245-ppu-train-relu-shared-scratch/scripts/variants.py) | [两次独立构建](experiments/02.245-ppu-train-relu-shared-scratch/data/) | [实测与适用范围](experiments/02.245-ppu-train-relu-shared-scratch/reports/results.md) |
| [02.246 共享工作区前后的设备核序](experiments/02.246-ppu-train-relu-shared-scratch-trace/README.md) | [逐步追踪](experiments/02.246-ppu-train-relu-shared-scratch-trace/scripts/trace.py) | [两次独立构建](experiments/02.246-ppu-train-relu-shared-scratch-trace/data/) | [实测与适用范围](experiments/02.246-ppu-train-relu-shared-scratch-trace/reports/results.md) |
| [02.247 从查询阶段取消 Lt 工作区](experiments/02.247-ppu-train-relu-zero-scratch/README.md) | [闭环训练](experiments/02.247-ppu-train-relu-zero-scratch/scripts/variants.py) | [两次独立构建](experiments/02.247-ppu-train-relu-zero-scratch/data/) | [实测与适用范围](experiments/02.247-ppu-train-relu-zero-scratch/reports/results.md) |
| [02.248 零工作区是否改变实际内核](experiments/02.248-ppu-train-relu-zero-scratch-trace/README.md) | [逐步追踪](experiments/02.248-ppu-train-relu-zero-scratch-trace/scripts/trace.py) | [两次独立构建](experiments/02.248-ppu-train-relu-zero-scratch-trace/data/) | [实测与适用范围](experiments/02.248-ppu-train-relu-zero-scratch-trace/reports/results.md) |

</details>

</details>

<details>
<summary><strong>05　收敛、长跑与训练启动开销</strong>　·　62 课</summary>

<details>
<summary>学习率变化、训练时长与停止判据　·　02.249–02.268</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.249 训练误差继续降低时，提前降学习率能否改善留出误差](experiments/02.249-ppu-train-relu-drop-timing/README.md) | [闭环训练](experiments/02.249-ppu-train-relu-drop-timing/scripts/variants.py) | [两次独立构建](experiments/02.249-ppu-train-relu-drop-timing/data/) | [实测与适用范围](experiments/02.249-ppu-train-relu-drop-timing/reports/results.md) |
| [02.250 三种衰减时点共用同一个更新核](experiments/02.250-ppu-train-relu-drop-timing-trace/README.md) | [逐步追踪](experiments/02.250-ppu-train-relu-drop-timing-trace/scripts/trace.py) | [两次独立构建](experiments/02.250-ppu-train-relu-drop-timing-trace/data/) | [实测与适用范围](experiments/02.250-ppu-train-relu-drop-timing-trace/reports/results.md) |
| [02.251 更换教师复核衰减时点和留出误差](experiments/02.251-ppu-train-relu-drop-recheck/README.md) | [闭环训练](experiments/02.251-ppu-train-relu-drop-recheck/scripts/variants.py) | [两次独立构建](experiments/02.251-ppu-train-relu-drop-recheck/data/) | [实测与适用范围](experiments/02.251-ppu-train-relu-drop-recheck/reports/results.md) |
| [02.252 新教师上的三日程核序复验](experiments/02.252-ppu-train-relu-drop-recheck-trace/README.md) | [逐步追踪](experiments/02.252-ppu-train-relu-drop-recheck-trace/scripts/trace.py) | [两次独立构建](experiments/02.252-ppu-train-relu-drop-recheck-trace/data/) | [实测与适用范围](experiments/02.252-ppu-train-relu-drop-recheck-trace/reports/results.md) |
| [02.253 实测到达验证误差目标的时间](experiments/02.253-ppu-train-relu-horizon-800/README.md) | [闭环训练](experiments/02.253-ppu-train-relu-horizon-800/scripts/variants.py) | [两次独立构建](experiments/02.253-ppu-train-relu-horizon-800/data/) | [实测与适用范围](experiments/02.253-ppu-train-relu-horizon-800/reports/results.md) |
| [02.254 复查完整窗的内核与遮罩](experiments/02.254-ppu-train-relu-horizon-800-trace/README.md) | [逐步追踪](experiments/02.254-ppu-train-relu-horizon-800-trace/scripts/trace.py) | [两次独立构建](experiments/02.254-ppu-train-relu-horizon-800-trace/data/) | [实测与适用范围](experiments/02.254-ppu-train-relu-horizon-800-trace/reports/results.md) |
| [02.255 在八步边界检查第一次达标](experiments/02.255-ppu-train-relu-horizon-1200-255/README.md) | [闭环训练](experiments/02.255-ppu-train-relu-horizon-1200-255/scripts/variants.py) | [两次独立构建](experiments/02.255-ppu-train-relu-horizon-1200-255/data/) | [实测与适用范围](experiments/02.255-ppu-train-relu-horizon-1200-255/reports/results.md) |
| [02.256 细化验证步距后的重放核序](experiments/02.256-ppu-train-relu-horizon-1200-255-trace/README.md) | [逐步追踪](experiments/02.256-ppu-train-relu-horizon-1200-255-trace/scripts/trace.py) | [两次独立构建](experiments/02.256-ppu-train-relu-horizon-1200-255-trace/data/) | [实测与适用范围](experiments/02.256-ppu-train-relu-horizon-1200-255-trace/reports/results.md) |
| [02.257 把验证和停止决策计入训练时间](experiments/02.257-ppu-train-relu-stop-decision/README.md) | [闭环训练](experiments/02.257-ppu-train-relu-stop-decision/scripts/variants.py) | [两次独立构建](experiments/02.257-ppu-train-relu-stop-decision/data/) | [实测与适用范围](experiments/02.257-ppu-train-relu-stop-decision/reports/results.md) |
| [02.258 完整训练窗追踪与把验证和停止决策计入训练时间](experiments/02.258-ppu-train-relu-stop-decision-trace/README.md) | [逐步追踪](experiments/02.258-ppu-train-relu-stop-decision-trace/scripts/trace.py) | [两次独立构建](experiments/02.258-ppu-train-relu-stop-decision-trace/data/) | [实测与适用范围](experiments/02.258-ppu-train-relu-stop-decision-trace/reports/results.md) |
| [02.259 比较连续达标与预留误差余量](experiments/02.259-ppu-train-relu-stop-guard-2000/README.md) | [闭环训练](experiments/02.259-ppu-train-relu-stop-guard-2000/scripts/variants.py) | [两次独立构建](experiments/02.259-ppu-train-relu-stop-guard-2000/data/) | [实测与适用范围](experiments/02.259-ppu-train-relu-stop-guard-2000/reports/results.md) |
| [02.260 完整训练窗追踪与比较连续达标与预留误差余量](experiments/02.260-ppu-train-relu-stop-guard-2000-trace/README.md) | [逐步追踪](experiments/02.260-ppu-train-relu-stop-guard-2000-trace/scripts/trace.py) | [两次独立构建](experiments/02.260-ppu-train-relu-stop-guard-2000-trace/data/) | [实测与适用范围](experiments/02.260-ppu-train-relu-stop-guard-2000-trace/reports/results.md) |
| [02.261 更换教师再验两种稳健判停规则](experiments/02.261-ppu-train-relu-stop-guard-2400/README.md) | [闭环训练](experiments/02.261-ppu-train-relu-stop-guard-2400/scripts/variants.py) | [两次独立构建](experiments/02.261-ppu-train-relu-stop-guard-2400/data/) | [实测与适用范围](experiments/02.261-ppu-train-relu-stop-guard-2400/reports/results.md) |
| [02.262 完整训练窗追踪与更换教师再验两种稳健判停规则](experiments/02.262-ppu-train-relu-stop-guard-2400-trace/README.md) | [逐步追踪](experiments/02.262-ppu-train-relu-stop-guard-2400-trace/scripts/trace.py) | [两次独立构建](experiments/02.262-ppu-train-relu-stop-guard-2400-trace/data/) | [实测与适用范围](experiments/02.262-ppu-train-relu-stop-guard-2400-trace/reports/results.md) |
| [02.263 延后首次验证能否省掉无效检查](experiments/02.263-ppu-train-relu-stop-delayed/README.md) | [闭环训练](experiments/02.263-ppu-train-relu-stop-delayed/scripts/variants.py) | [两次独立构建](experiments/02.263-ppu-train-relu-stop-delayed/data/) | [实测与适用范围](experiments/02.263-ppu-train-relu-stop-delayed/reports/results.md) |
| [02.264 完整训练窗追踪与延后首次验证能否省掉无效检查](experiments/02.264-ppu-train-relu-stop-delayed-trace/README.md) | [逐步追踪](experiments/02.264-ppu-train-relu-stop-delayed-trace/scripts/trace.py) | [两次独立构建](experiments/02.264-ppu-train-relu-stop-delayed-trace/data/) | [实测与适用范围](experiments/02.264-ppu-train-relu-stop-delayed-trace/reports/results.md) |
| [02.265 缩小验证批次的耗时与误判](experiments/02.265-ppu-train-relu-stop-subset-3200/README.md) | [闭环训练](experiments/02.265-ppu-train-relu-stop-subset-3200/scripts/variants.py) | [两次独立构建](experiments/02.265-ppu-train-relu-stop-subset-3200/data/) | [实测与适用范围](experiments/02.265-ppu-train-relu-stop-subset-3200/reports/results.md) |
| [02.266 完整训练窗追踪与缩小验证批次的耗时与误判](experiments/02.266-ppu-train-relu-stop-subset-3200-trace/README.md) | [逐步追踪](experiments/02.266-ppu-train-relu-stop-subset-3200-trace/scripts/trace.py) | [两次独立构建](experiments/02.266-ppu-train-relu-stop-subset-3200-trace/data/) | [实测与适用范围](experiments/02.266-ppu-train-relu-stop-subset-3200-trace/reports/results.md) |
| [02.267 更换样本复验缩小验证集的选择偏差](experiments/02.267-ppu-train-relu-stop-subset-3600/README.md) | [闭环训练](experiments/02.267-ppu-train-relu-stop-subset-3600/scripts/variants.py) | [两次独立构建](experiments/02.267-ppu-train-relu-stop-subset-3600/data/) | [实测与适用范围](experiments/02.267-ppu-train-relu-stop-subset-3600/reports/results.md) |
| [02.268 完整训练窗追踪与更换样本复验缩小验证集的选择偏差](experiments/02.268-ppu-train-relu-stop-subset-3600-trace/README.md) | [逐步追踪](experiments/02.268-ppu-train-relu-stop-subset-3600-trace/scripts/trace.py) | [两次独立构建](experiments/02.268-ppu-train-relu-stop-subset-3600-trace/data/) | [实测与适用范围](experiments/02.268-ppu-train-relu-stop-subset-3600-trace/reports/results.md) |

</details>

<details>
<summary>多组输入、图副本与数据暂存　·　02.269–02.282</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.269 增加训练样本多样性能否改善留出误差](experiments/02.269-ppu-train-relu-banks-4000/README.md) | [闭环训练](experiments/02.269-ppu-train-relu-banks-4000/scripts/variants.py) | [两次独立构建](experiments/02.269-ppu-train-relu-banks-4000/data/) | [实测与适用范围](experiments/02.269-ppu-train-relu-banks-4000/reports/results.md) |
| [02.270 多组输入轮换时的训练图核序](experiments/02.270-ppu-train-relu-banks-4000-trace/README.md) | [逐步追踪](experiments/02.270-ppu-train-relu-banks-4000-trace/scripts/trace.py) | [两次独立构建](experiments/02.270-ppu-train-relu-banks-4000-trace/data/) | [实测与适用范围](experiments/02.270-ppu-train-relu-banks-4000-trace/reports/results.md) |
| [02.271 四组到十六组输入的留出收益与图准备成本](experiments/02.271-ppu-train-relu-banks-4000-set-271/README.md) | [闭环训练](experiments/02.271-ppu-train-relu-banks-4000-set-271/scripts/variants.py) | [两次独立构建](experiments/02.271-ppu-train-relu-banks-4000-set-271/data/) | [实测与适用范围](experiments/02.271-ppu-train-relu-banks-4000-set-271/reports/results.md) |
| [02.272 扩大驻留集后的核序与间隔](experiments/02.272-ppu-train-relu-banks-4000-set-271-trace/README.md) | [逐步追踪](experiments/02.272-ppu-train-relu-banks-4000-set-271-trace/scripts/trace.py) | [两次独立构建](experiments/02.272-ppu-train-relu-banks-4000-set-271-trace/data/) | [实测与适用范围](experiments/02.272-ppu-train-relu-banks-4000-set-271-trace/reports/results.md) |
| [02.273 把 768 步从六次遍历改成单次遍历](experiments/02.273-ppu-train-relu-banks-4000-set-273/README.md) | [闭环训练](experiments/02.273-ppu-train-relu-banks-4000-set-273/scripts/variants.py) | [两次独立构建](experiments/02.273-ppu-train-relu-banks-4000-set-273/data/) | [实测与适用范围](experiments/02.273-ppu-train-relu-banks-4000-set-273/reports/results.md) |
| [02.274 单次遍历与重复输入的时间分解](experiments/02.274-ppu-train-relu-banks-4000-set-273-trace/README.md) | [逐步追踪](experiments/02.274-ppu-train-relu-banks-4000-set-273-trace/scripts/trace.py) | [两次独立构建](experiments/02.274-ppu-train-relu-banks-4000-set-273-trace/data/) | [实测与适用范围](experiments/02.274-ppu-train-relu-banks-4000-set-273-trace/reports/results.md) |
| [02.275 固定样本后分离输入和标签地址轮换成本](experiments/02.275-ppu-train-relu-replicas-275/README.md) | [闭环训练](experiments/02.275-ppu-train-relu-replicas-275/scripts/variants.py) | [两次独立构建](experiments/02.275-ppu-train-relu-replicas-275/data/) | [实测与适用范围](experiments/02.275-ppu-train-relu-replicas-275/reports/results.md) |
| [02.276 分解输入与标签复用变化对两层前向的影响](experiments/02.276-ppu-train-relu-replicas-275-trace/README.md) | [逐步追踪](experiments/02.276-ppu-train-relu-replicas-275-trace/scripts/trace.py) | [两次独立构建](experiments/02.276-ppu-train-relu-replicas-275-trace/data/) | [实测与适用范围](experiments/02.276-ppu-train-relu-replicas-275-trace/reports/results.md) |
| [02.277 十六组输入在单图中转和多图直读之间的取舍](experiments/02.277-ppu-train-relu-staging-277/README.md) | [闭环训练](experiments/02.277-ppu-train-relu-staging-277/scripts/variants.py) | [两次独立构建](experiments/02.277-ppu-train-relu-staging-277/data/) | [实测与适用范围](experiments/02.277-ppu-train-relu-staging-277/reports/results.md) |
| [02.278 逐窗核对设备复制量与训练核序](experiments/02.278-ppu-train-relu-staging-277-trace/README.md) | [逐步追踪](experiments/02.278-ppu-train-relu-staging-277-trace/scripts/trace.py) | [两次独立构建](experiments/02.278-ppu-train-relu-staging-277-trace/data/) | [实测与适用范围](experiments/02.278-ppu-train-relu-staging-277-trace/reports/results.md) |
| [02.279 单次遍历时比较九十六图直读与单图中转](experiments/02.279-ppu-train-relu-staging-279/README.md) | [闭环训练](experiments/02.279-ppu-train-relu-staging-279/scripts/variants.py) | [两次独立构建](experiments/02.279-ppu-train-relu-staging-279/data/) | [实测与适用范围](experiments/02.279-ppu-train-relu-staging-279/reports/results.md) |
| [02.280 全量驻留训练的复制事件与前向变化](experiments/02.280-ppu-train-relu-staging-279-trace/README.md) | [逐步追踪](experiments/02.280-ppu-train-relu-staging-279-trace/scripts/trace.py) | [两次独立构建](experiments/02.280-ppu-train-relu-staging-279-trace/data/) | [实测与适用范围](experiments/02.280-ppu-train-relu-staging-279-trace/reports/results.md) |
| [02.281 更换教师复核输入与标签地址敏感性](experiments/02.281-ppu-train-relu-replicas-281/README.md) | [闭环训练](experiments/02.281-ppu-train-relu-replicas-281/scripts/variants.py) | [两次独立构建](experiments/02.281-ppu-train-relu-replicas-281/data/) | [实测与适用范围](experiments/02.281-ppu-train-relu-replicas-281/reports/results.md) |
| [02.282 独立样本复核两层前向时间变化](experiments/02.282-ppu-train-relu-replicas-281-trace/README.md) | [逐步追踪](experiments/02.282-ppu-train-relu-replicas-281-trace/scripts/trace.py) | [两次独立构建](experiments/02.282-ppu-train-relu-replicas-281-trace/data/) | [实测与适用范围](experiments/02.282-ppu-train-relu-replicas-281-trace/reports/results.md) |

</details>

<details>
<summary>首次启动与重放开销　·　02.283–02.298</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.283 十六组输入从捕获到首个有效训练窗的实测](experiments/02.283-ppu-train-relu-start-283/README.md) | [闭环训练](experiments/02.283-ppu-train-relu-start-283/scripts/variants.py) | [两次独立构建](experiments/02.283-ppu-train-relu-start-283/data/) | [实测与适用范围](experiments/02.283-ppu-train-relu-start-283/reports/results.md) |
| [02.284 十六组输入的稳态复制与训练核序](experiments/02.284-ppu-train-relu-start-283-trace/README.md) | [逐步追踪](experiments/02.284-ppu-train-relu-start-283-trace/scripts/trace.py) | [两次独立构建](experiments/02.284-ppu-train-relu-start-283-trace/data/) | [实测与适用范围](experiments/02.284-ppu-train-relu-start-283-trace/reports/results.md) |
| [02.285 取消额外预热后实测九十六组输入的首窗](experiments/02.285-ppu-train-relu-start-285/README.md) | [闭环训练](experiments/02.285-ppu-train-relu-start-285/scripts/variants.py) | [两次独立构建](experiments/02.285-ppu-train-relu-start-285/data/) | [实测与适用范围](experiments/02.285-ppu-train-relu-start-285/reports/results.md) |
| [02.286 单次遍历的设备内复制与计算分解](experiments/02.286-ppu-train-relu-start-285-trace/README.md) | [逐步追踪](experiments/02.286-ppu-train-relu-start-285-trace/scripts/trace.py) | [两次独立构建](experiments/02.286-ppu-train-relu-start-285-trace/data/) | [实测与适用范围](experiments/02.286-ppu-train-relu-start-285-trace/reports/results.md) |
| [02.287 同一组数据的单图复制负对照](experiments/02.287-ppu-train-relu-start-287/README.md) | [闭环训练](experiments/02.287-ppu-train-relu-start-287/scripts/variants.py) | [两次独立构建](experiments/02.287-ppu-train-relu-start-287/data/) | [实测与适用范围](experiments/02.287-ppu-train-relu-start-287/reports/results.md) |
| [02.288 只用一组数据验证复制成本](experiments/02.288-ppu-train-relu-start-287-trace/README.md) | [逐步追踪](experiments/02.288-ppu-train-relu-start-287-trace/scripts/trace.py) | [两次独立构建](experiments/02.288-ppu-train-relu-start-287-trace/data/) | [实测与适用范围](experiments/02.288-ppu-train-relu-start-287-trace/reports/results.md) |
| [02.289 从两张图降到一张能否收回复制成本](experiments/02.289-ppu-train-relu-start-289/README.md) | [闭环训练](experiments/02.289-ppu-train-relu-start-289/scripts/variants.py) | [两次独立构建](experiments/02.289-ppu-train-relu-start-289/data/) | [实测与适用范围](experiments/02.289-ppu-train-relu-start-289/reports/results.md) |
| [02.290 两组输入的复制量与核间隔](experiments/02.290-ppu-train-relu-start-289-trace/README.md) | [逐步追踪](experiments/02.290-ppu-train-relu-start-289-trace/scripts/trace.py) | [两次独立构建](experiments/02.290-ppu-train-relu-start-289-trace/data/) | [实测与适用范围](experiments/02.290-ppu-train-relu-start-289-trace/reports/results.md) |
| [02.291 四组输入的首窗耗时与复制代价](experiments/02.291-ppu-train-relu-start-291/README.md) | [闭环训练](experiments/02.291-ppu-train-relu-start-291/scripts/variants.py) | [两次独立构建](experiments/02.291-ppu-train-relu-start-291/data/) | [实测与适用范围](experiments/02.291-ppu-train-relu-start-291/reports/results.md) |
| [02.292 四组输入的直接读取与中转核序](experiments/02.292-ppu-train-relu-start-291-trace/README.md) | [逐步追踪](experiments/02.292-ppu-train-relu-start-291-trace/scripts/trace.py) | [两次独立构建](experiments/02.292-ppu-train-relu-start-291-trace/data/) | [实测与适用范围](experiments/02.292-ppu-train-relu-start-291-trace/reports/results.md) |
| [02.293 八组输入时首窗切换判据是否成立](experiments/02.293-ppu-train-relu-start-293/README.md) | [闭环训练](experiments/02.293-ppu-train-relu-start-293/scripts/variants.py) | [两次独立构建](experiments/02.293-ppu-train-relu-start-293/data/) | [实测与适用范围](experiments/02.293-ppu-train-relu-start-293/reports/results.md) |
| [02.294 八组输入下的单图复制开销](experiments/02.294-ppu-train-relu-start-293-trace/README.md) | [逐步追踪](experiments/02.294-ppu-train-relu-start-293-trace/scripts/trace.py) | [两次独立构建](experiments/02.294-ppu-train-relu-start-293-trace/data/) | [实测与适用范围](experiments/02.294-ppu-train-relu-start-293-trace/reports/results.md) |
| [02.295 交换执行位置复核四组输入的首窗收益](experiments/02.295-ppu-train-relu-start-295/README.md) | [闭环训练](experiments/02.295-ppu-train-relu-start-295/scripts/variants.py) | [两次独立构建](experiments/02.295-ppu-train-relu-start-295/data/) | [实测与适用范围](experiments/02.295-ppu-train-relu-start-295/reports/results.md) |
| [02.296 四组顺序复验的独立稳态追踪](experiments/02.296-ppu-train-relu-start-295-trace/README.md) | [逐步追踪](experiments/02.296-ppu-train-relu-start-295-trace/scripts/trace.py) | [两次独立构建](experiments/02.296-ppu-train-relu-start-295-trace/data/) | [实测与适用范围](experiments/02.296-ppu-train-relu-start-295-trace/reports/results.md) |
| [02.297 交换执行位置复核八组输入的首窗判据](experiments/02.297-ppu-train-relu-start-297/README.md) | [闭环训练](experiments/02.297-ppu-train-relu-start-297/scripts/variants.py) | [两次独立构建](experiments/02.297-ppu-train-relu-start-297/data/) | [实测与适用范围](experiments/02.297-ppu-train-relu-start-297/reports/results.md) |
| [02.298 八组顺序复验的独立稳态追踪](experiments/02.298-ppu-train-relu-start-297-trace/README.md) | [逐步追踪](experiments/02.298-ppu-train-relu-start-297-trace/scripts/trace.py) | [两次独立构建](experiments/02.298-ppu-train-relu-start-297-trace/data/) | [实测与适用范围](experiments/02.298-ppu-train-relu-start-297-trace/reports/results.md) |

</details>

<details>
<summary>异步执行与主机提交　·　02.299–02.310</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.299 双缓冲能否把设备内复制与训练重叠](experiments/02.299-ppu-train-relu-async-299/README.md) | [闭环训练](experiments/02.299-ppu-train-relu-async-299/scripts/variants.py) | [两次独立构建](experiments/02.299-ppu-train-relu-async-299/data/) | [实测与适用范围](experiments/02.299-ppu-train-relu-async-299/reports/results.md) |
| [02.300 逐事件测量复制与计算的时间交集](experiments/02.300-ppu-train-relu-async-299-trace/README.md) | [逐步追踪](experiments/02.300-ppu-train-relu-async-299-trace/scripts/trace.py) | [两次独立构建](experiments/02.300-ppu-train-relu-async-299-trace/data/) | [实测与适用范围](experiments/02.300-ppu-train-relu-async-299-trace/reports/results.md) |
| [02.301 分离跨流同步和双缓冲的作用](experiments/02.301-ppu-train-relu-async-301/README.md) | [闭环训练](experiments/02.301-ppu-train-relu-async-301/scripts/variants.py) | [两次独立构建](experiments/02.301-ppu-train-relu-async-301/data/) | [实测与适用范围](experiments/02.301-ppu-train-relu-async-301/reports/results.md) |
| [02.302 单槽与双槽的等待及时间交集](experiments/02.302-ppu-train-relu-async-301-trace/README.md) | [逐步追踪](experiments/02.302-ppu-train-relu-async-301-trace/scripts/trace.py) | [两次独立构建](experiments/02.302-ppu-train-relu-async-301-trace/data/) | [实测与适用范围](experiments/02.302-ppu-train-relu-async-301-trace/reports/results.md) |
| [02.303 锁页主机输入的双缓冲训练](experiments/02.303-ppu-train-relu-host-303/README.md) | [闭环训练](experiments/02.303-ppu-train-relu-host-303/scripts/variants.py) | [两次独立构建](experiments/02.303-ppu-train-relu-host-303/data/) | [实测与适用范围](experiments/02.303-ppu-train-relu-host-303/reports/results.md) |
| [02.304 主机上传与训练核的真实重叠量](experiments/02.304-ppu-train-relu-host-303-trace/README.md) | [逐步追踪](experiments/02.304-ppu-train-relu-host-303-trace/scripts/trace.py) | [两次独立构建](experiments/02.304-ppu-train-relu-host-303-trace/data/) | [实测与适用范围](experiments/02.304-ppu-train-relu-host-303-trace/reports/results.md) |
| [02.305 更换教师检验主机上传的槽位与流水深度](experiments/02.305-ppu-train-relu-host-305/README.md) | [闭环训练](experiments/02.305-ppu-train-relu-host-305/scripts/variants.py) | [两次独立构建](experiments/02.305-ppu-train-relu-host-305/data/) | [实测与适用范围](experiments/02.305-ppu-train-relu-host-305/reports/results.md) |
| [02.306 一槽二槽四槽的跨流时间分解](experiments/02.306-ppu-train-relu-host-305-trace/README.md) | [逐步追踪](experiments/02.306-ppu-train-relu-host-305-trace/scripts/trace.py) | [两次独立构建](experiments/02.306-ppu-train-relu-host-305-trace/data/) | [实测与适用范围](experiments/02.306-ppu-train-relu-host-305-trace/reports/results.md) |
| [02.307 普通可分页内存的主机传输开销](experiments/02.307-ppu-train-relu-host-307/README.md) | [闭环训练](experiments/02.307-ppu-train-relu-host-307/scripts/variants.py) | [两次独立构建](experiments/02.307-ppu-train-relu-host-307/data/) | [实测与适用范围](experiments/02.307-ppu-train-relu-host-307/reports/results.md) |
| [02.308 可分页输入的设备传输时间与空隙](experiments/02.308-ppu-train-relu-host-307-trace/README.md) | [逐步追踪](experiments/02.308-ppu-train-relu-host-307-trace/scripts/trace.py) | [两次独立构建](experiments/02.308-ppu-train-relu-host-307-trace/data/) | [实测与适用范围](experiments/02.308-ppu-train-relu-host-307-trace/reports/results.md) |
| [02.309 每八步更换锁页输入，整窗无重复](experiments/02.309-ppu-train-relu-host-309/README.md) | [闭环训练](experiments/02.309-ppu-train-relu-host-309/scripts/variants.py) | [两次独立构建](experiments/02.309-ppu-train-relu-host-309/data/) | [实测与适用范围](experiments/02.309-ppu-train-relu-host-309/reports/results.md) |
| [02.310 不重复输入下的双流传输时序](experiments/02.310-ppu-train-relu-host-309-trace/README.md) | [逐步追踪](experiments/02.310-ppu-train-relu-host-309-trace/scripts/trace.py) | [两次独立构建](experiments/02.310-ppu-train-relu-host-309-trace/data/) | [实测与适用范围](experiments/02.310-ppu-train-relu-host-309-trace/reports/results.md) |

</details>

</details>

<details>
<summary><strong>06　集合通信与计算重叠</strong>　·　13 课</summary>

<details>
<summary>拓扑、带宽模型与 AllReduce 算法　·　02.314–02.318</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.314 H200 双节点拓扑](experiments/02.314-h200-topology/README.md) | [采集器](experiments/02.314-h200-topology/scripts/collect.py) | [双节点快照](experiments/02.314-h200-topology/data/) | [拓扑与端口速率](experiments/02.314-h200-topology/reports/results.md) |
| [02.315 单节点 NCCL](experiments/02.315-h200-nccl/README.md) | [测量与复算](experiments/02.315-h200-nccl/scripts/) | [双轮采样](experiments/02.315-h200-nccl/data/) · [8 卡补测](experiments/02.315-h200-nccl/check8/) | [练习与实测](experiments/02.315-h200-nccl/reports/results.md) |
| [02.316 H200 和 ZW-M890P 多节点集合通信](experiments/02.316-multinode/README.md) | [脚本](experiments/02.316-multinode/scripts/) | [采样](experiments/02.316-multinode/data/) | [结果](experiments/02.316-multinode/reports/summary.csv) |
| [02.317 同样 16 卡，不同操作的排名反转](experiments/02.317-collective-model/README.md) | [脚本](experiments/02.317-collective-model/scripts/) | 见课内来源 | [结果](experiments/02.317-collective-model/reports/) |
| [02.318 8 卡 AllReduce 的算法设置](experiments/02.318-nccl-algorithms/README.md) | [脚本](experiments/02.318-nccl-algorithms/scripts/) | [采样](experiments/02.318-nccl-algorithms/data/) | [结果](experiments/02.318-nccl-algorithms/reports/summary.csv) |

</details>

<details>
<summary>空闲复测、RoCE 与 NCCL 网卡调优　·　02.520–02.521</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.520 空闲条件下复测双节点集合通信](experiments/02.520-idle-collectives/README.md) | [脚本](experiments/02.520-idle-collectives/scripts/) | [采样](experiments/02.520-idle-collectives/data/) | [结果](experiments/02.520-idle-collectives/reports/summary.csv) |
| [02.521 H200 单机与双机 NCCL 调参](experiments/02.521-h200-nccl-paths/README.md) | [复现脚本](experiments/02.521-h200-nccl-paths/scripts/) | [空闲检查与采样](experiments/02.521-h200-nccl-paths/data/) | [各参数对照](experiments/02.521-h200-nccl-paths/reports/paths.svg) |

</details>

<details>
<summary>通信与 GEMM 重叠、CTA 限制与净收益　·　02.312、02.319、02.322、02.522–02.523</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.312 双卡梯度归约和反向计算重叠](experiments/02.312-gradient-overlap/README.md) | [测量脚本](experiments/02.312-gradient-overlap/scripts/overlap.py) | [两次实验](experiments/02.312-gradient-overlap/data/) | [复算与结论](experiments/02.312-gradient-overlap/reports/results.md) |
| [02.319 通信提前发起，什么时候更慢](experiments/02.319-communication-gemm/README.md) | [脚本](experiments/02.319-communication-gemm/scripts/) | [采样](experiments/02.319-communication-gemm/data/) | [结果](experiments/02.319-communication-gemm/reports/summary.csv) |
| [02.322 有重叠为什么还变慢](experiments/02.322-overlap-trace/README.md) | [脚本](experiments/02.322-overlap-trace/scripts/) | [采样](experiments/02.322-overlap-trace/data/) | [结果](experiments/02.322-overlap-trace/reports/summary.csv) |
| [02.522 H200 通信与 GEMM 重叠](experiments/02.522-h200-overlap-ctas/README.md) | [CTA 对照脚本](experiments/02.522-h200-overlap-ctas/scripts/) | [本课实测](experiments/02.522-h200-overlap-ctas/data/) · [02.319 逐卡样本](experiments/02.319-communication-gemm/data/h/) | [实测热图](experiments/02.522-h200-overlap-ctas/reports/overlap.svg) · [历史时间预算](experiments/02.522-h200-overlap-ctas/reports/historical.csv) |
| [02.523 通信重叠到底省了多少时间？](experiments/02.523-overlap-budget/README.md) | [逐窗复算](experiments/02.523-overlap-budget/scripts/analyze.py) | [02.522 样本](experiments/02.522-h200-overlap-ctas/data/) | [窗口](experiments/02.523-overlap-budget/reports/windows.csv) · [分轮汇总](experiments/02.523-overlap-budget/reports/summary.csv) |

</details>

<details>
<summary>多机启动与端口检查　·　02.486</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.486 多机启动前检查端口](experiments/02.316-multinode/README.md#启动前检查-rendezvous-端口) | [检查脚本](experiments/02.316-multinode/scripts/check_port.py) | 本地回归 | [测试](tests/test_rendezvous_486.py) |

</details>

</details>

<details>
<summary><strong>07　DataLoader、锁页内存与传输</strong>　·　87 课</summary>

<details>
<summary>CPU 准备、存储、复制流与预取　·　02.311、02.313、02.334–02.345</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.311 真实 DataLoader、CPU 打包与锁页预取](experiments/02.311-loader/README.md) | [测量脚本](experiments/02.311-loader/scripts/loader.py) | [两次实验](experiments/02.311-loader/data/) | [复算与结论](experiments/02.311-loader/reports/results.md) |
| [02.313 DataLoader 和双卡训练联测](experiments/02.313-loader-allreduce/README.md) | [测量脚本](experiments/02.313-loader-allreduce/scripts/joint.py) | [两次实验](experiments/02.313-loader-allreduce/data/) | [复算与结论](experiments/02.313-loader-allreduce/reports/results.md) |
| [02.334 每卡开几个 DataLoader worker？](experiments/02.334-ddp-loader/README.md) | [脚本](experiments/02.334-ddp-loader/scripts/) | [采样](experiments/02.334-ddp-loader/data/) | [结果](experiments/02.334-ddp-loader/reports/summary.csv) |
| [02.335 独立复制流还需要双槽吗？](experiments/02.335-ddp-copy-stream/README.md) | [脚本](experiments/02.335-ddp-copy-stream/scripts/) | [采样](experiments/02.335-ddp-copy-stream/data/) | [结果](experiments/02.335-ddp-copy-stream/reports/summary.csv) |
| [02.336 next 快了，为什么整步更慢？](experiments/02.336-ddp-input-stages/README.md) | [脚本](experiments/02.336-ddp-input-stages/scripts/) | [采样](experiments/02.336-ddp-input-stages/data/) | [结果](experiments/02.336-ddp-input-stages/reports/summary.csv) |
| [02.337 取消上传，保留取数，H200 的退化会消失吗？](experiments/02.337-ddp-loader-bypass/README.md) | [脚本](experiments/02.337-ddp-loader-bypass/scripts/) | [采样](experiments/02.337-ddp-loader-bypass/data/) | [结果](experiments/02.337-ddp-loader-bypass/reports/summary.csv) |
| [02.338 只让两个 worker 存在，训练就会变慢吗？](experiments/02.338-loader-cpu/README.md) | [脚本](experiments/02.338-loader-cpu/scripts/) | [采样](experiments/02.338-loader-cpu/data/) | [结果](experiments/02.338-loader-cpu/reports/summary.csv) |
| [02.339 把重排结果直接写进共享槽](experiments/02.339-loader-storage/README.md) | [脚本](experiments/02.339-loader-storage/scripts/) | [采样](experiments/02.339-loader-storage/data/) | [结果](experiments/02.339-loader-storage/reports/summary.csv) |
| [02.340 分清行重排和输出存储的代价](experiments/02.340-loader-allocation/README.md) | [脚本](experiments/02.340-loader-allocation/scripts/) | [采样](experiments/02.340-loader-allocation/data/) | [结果](experiments/02.340-loader-allocation/reports/summary.csv) |
| [02.341 用变化批次排除读旧数据](experiments/02.341-loader-validation/README.md) | [脚本](experiments/02.341-loader-validation/scripts/) | [采样](experiments/02.341-loader-validation/data/) | [结果](experiments/02.341-loader-validation/reports/summary.csv) |
| [02.342 每次都调用 share_memory_ 能否解决问题？](experiments/02.342-loader-sharing/README.md) | [脚本](experiments/02.342-loader-sharing/scripts/) | [采样](experiments/02.342-loader-sharing/data/) | [结果](experiments/02.342-loader-sharing/reports/summary.csv) |
| [02.343 进程间只传槽序号，会更快吗？](experiments/02.343-loader-ticket/README.md) | [脚本](experiments/02.343-loader-ticket/scripts/) | [采样](experiments/02.343-loader-ticket/data/) | [结果](experiments/02.343-loader-ticket/reports/summary.csv) |
| [02.344 一个 rank 取数慢，能靠更深的队列补上吗？](experiments/02.344-ddp-prefetch/README.md) | [脚本](experiments/02.344-ddp-prefetch/scripts/) | [采样](experiments/02.344-ddp-prefetch/data/) | [结果](experiments/02.344-ddp-prefetch/reports/summary.csv) |
| [02.345 逐步同步改变预取收益](experiments/02.345-ddp-drain/README.md) | [脚本](experiments/02.345-ddp-drain/scripts/) | [采样](experiments/02.345-ddp-drain/data/) | [结果](experiments/02.345-ddp-drain/reports/summary.csv) |

</details>

<details>
<summary>慢卡、周期性延迟与队列供给　·　02.346–02.363</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.346 一张卡晚到，谁在等？](experiments/02.346-ddp-straggler/README.md) | [脚本](experiments/02.346-ddp-straggler/scripts/) | [采样](experiments/02.346-ddp-straggler/data/) | [结果](experiments/02.346-ddp-straggler/reports/summary.csv) |
| [02.347 三个桶为什么能等出超过整步的时间？](experiments/02.347-ddp-bucket-wait/README.md) | [脚本](experiments/02.347-ddp-bucket-wait/scripts/) | [采样](experiments/02.347-ddp-bucket-wait/data/) | [结果](experiments/02.347-ddp-bucket-wait/reports/summary.csv) |
| [02.348 把同一处 12 ms 停顿移到反向末端](experiments/02.348-ddp-late-layer/README.md) | [脚本](experiments/02.348-ddp-late-layer/scripts/) | [采样](experiments/02.348-ddp-late-layer/data/) | [结果](experiments/02.348-ddp-late-layer/reports/summary.csv) |
| [02.349 原生 DDP 的三个归约核会同时等吗？](experiments/02.349-ddp-native-trace/README.md) | [脚本](experiments/02.349-ddp-native-trace/scripts/) | [采样](experiments/02.349-ddp-native-trace/data/) | [结果](experiments/02.349-ddp-native-trace/reports/summary.csv) |
| [02.350 同样能预取八批，多几个 worker 会怎样？](experiments/02.350-ddp-supply/README.md) | [脚本](experiments/02.350-ddp-supply/scripts/) | [采样](experiments/02.350-ddp-supply/data/) | [结果](experiments/02.350-ddp-supply/reports/summary.csv) |
| [02.351 平均每批都多 4 ms，为什么整窗吞吐不同？](experiments/02.351-ddp-periodicity/README.md) | [脚本](experiments/02.351-ddp-periodicity/scripts/) | [采样](experiments/02.351-ddp-periodicity/data/) | [结果](experiments/02.351-ddp-periodicity/reports/summary.csv) |
| [02.352 1 ms 的迟到，整步也一定变慢 1 ms 吗？](experiments/02.352-ddp-delay-sweep/README.md) | [脚本](experiments/02.352-ddp-delay-sweep/scripts/) | [采样](experiments/02.352-ddp-delay-sweep/data/) | [结果](experiments/02.352-ddp-delay-sweep/reports/summary.csv) |
| [02.353 排空计算流后，被隐藏的主机暂停去了哪里？](experiments/02.353-ddp-stream-fence/README.md) | [脚本](experiments/02.353-ddp-stream-fence/scripts/) | [采样](experiments/02.353-ddp-stream-fence/data/) | [结果](experiments/02.353-ddp-stream-fence/reports/summary.csv) |
| [02.354 为什么有时增加一个 worker 就能避开周期性慢批？](experiments/02.354-ddp-worker-cycle/README.md) | [脚本](experiments/02.354-ddp-worker-cycle/scripts/) | [采样](experiments/02.354-ddp-worker-cycle/data/) | [结果](experiments/02.354-ddp-worker-cycle/reports/summary.csv) |
| [02.355 只校准一个点，能预测其他延迟吗？](experiments/02.355-ddp-slack-model/README.md) | [脚本](experiments/02.355-ddp-slack-model/scripts/) | [采样](experiments/02.355-ddp-slack-model/data/) | [结果](experiments/02.355-ddp-slack-model/reports/summary.csv) |
| [02.356 单步看得到的延迟，在连续训练中还剩多少？](experiments/02.356-ddp-delay-window/README.md) | [脚本](experiments/02.356-ddp-delay-window/scripts/) | [采样](experiments/02.356-ddp-delay-window/data/) | [结果](experiments/02.356-ddp-delay-window/reports/summary.csv) |
| [02.357 同样 32 次停顿，集中在一张卡还是分给 16 张卡？](experiments/02.357-ddp-rank-rotation/README.md) | [脚本](experiments/02.357-ddp-rank-rotation/scripts/) | [采样](experiments/02.357-ddp-rank-rotation/data/) | [结果](experiments/02.357-ddp-rank-rotation/reports/summary.csv) |
| [02.358 能多提交几步，对间歇等待有多大帮助？](experiments/02.358-ddp-inflight/README.md) | [脚本](experiments/02.358-ddp-inflight/scripts/) | [采样](experiments/02.358-ddp-inflight/data/) | [结果](experiments/02.358-ddp-inflight/reports/summary.csv) |
| [02.359 等待总量相同，窗口开头和末尾为什么不一样？](experiments/02.359-ddp-shock-spacing/README.md) | [脚本](experiments/02.359-ddp-shock-spacing/scripts/) | [采样](experiments/02.359-ddp-shock-spacing/data/) | [结果](experiments/02.359-ddp-shock-spacing/reports/summary.csv) |
| [02.360 每卡的暂停预算都相同，按哪几步分配还重要吗？](experiments/02.360-ddp-delay-phase/README.md) | [脚本](experiments/02.360-ddp-delay-phase/scripts/) | [采样](experiments/02.360-ddp-delay-phase/data/) | [结果](experiments/02.360-ddp-delay-phase/reports/summary.csv) |
| [02.361 真实 GEMM 工作不均，轮换重卡能否恢复吞吐？](experiments/02.361-ddp-shape-skew/README.md) | [脚本](experiments/02.361-ddp-shape-skew/scripts/) | [采样](experiments/02.361-ddp-shape-skew/data/) | [结果](experiments/02.361-ddp-shape-skew/reports/summary.csv) |
| [02.362 从暂停排程预测整窗增量](experiments/02.362-ddp-queue-model/README.md) | [脚本](experiments/02.362-ddp-queue-model/scripts/) | 见课内来源 | [结果](experiments/02.362-ddp-queue-model/reports/summary.csv) |
| [02.363 换步数和等待间隔后，队列模型还准吗？](experiments/02.363-ddp-queue-holdout/README.md) | [脚本](experiments/02.363-ddp-queue-holdout/scripts/) | [采样](experiments/02.363-ddp-queue-holdout/data/) | [结果](experiments/02.363-ddp-queue-holdout/reports/summary.csv) |

</details>

<details>
<summary>输入流水线、异步搬运与锁页复用　·　02.413–02.424</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.413 多分配一个槽和跨步预取各有多少收益？](experiments/02.413-ddp-input-pipeline/README.md) | [脚本](experiments/02.413-ddp-input-pipeline/scripts/) | [采样](experiments/02.413-ddp-input-pipeline/data/) | [结果](experiments/02.413-ddp-input-pipeline/reports/summary.csv) |
| [02.414 等待几乎消失，整步一定会变快吗？](experiments/02.414-ddp-prefetch-events/README.md) | [脚本](experiments/02.414-ddp-prefetch-events/scripts/) | [采样](experiments/02.414-ddp-prefetch-events/data/) | [结果](experiments/02.414-ddp-prefetch-events/reports/summary.csv) |
| [02.415 H2D 接入后双槽还能守住预算吗？](experiments/02.415-ddp-pinned-redistribution/README.md) | [脚本](experiments/02.415-ddp-pinned-redistribution/scripts/) | [采样](experiments/02.415-ddp-pinned-redistribution/data/) | [结果](experiments/02.415-ddp-pinned-redistribution/reports/summary.csv) |
| [02.416 能省掉 18 MiB 的转发暂存区吗？](experiments/02.416-ddp-output-reuse/README.md) | [脚本](experiments/02.416-ddp-output-reuse/scripts/) | [采样](experiments/02.416-ddp-output-reuse/data/) | [结果](experiments/02.416-ddp-output-reuse/reports/summary.csv) |
| [02.417 加上取回行数的同步，还剩下多少预取收益？](experiments/02.417-ddp-online-counts/README.md) | [脚本](experiments/02.417-ddp-online-counts/scripts/) | [采样](experiments/02.417-ddp-online-counts/data/) | [结果](experiments/02.417-ddp-online-counts/reports/summary.csv) |
| [02.418 DataLoader 的 pin_memory=True 何时有收益？](experiments/02.418-ddp-loader-transfer/README.md) | [脚本](experiments/02.418-ddp-loader-transfer/scripts/) | [采样](experiments/02.418-ddp-loader-transfer/data/) | [结果](experiments/02.418-ddp-loader-transfer/reports/summary.csv) |
| [02.419 启一个后台线程，锁页复制就能完全隐藏吗？](experiments/02.419-ppu-loader-thread/README.md) | [脚本](experiments/02.419-ppu-loader-thread/scripts/) | [采样](experiments/02.419-ppu-loader-thread/data/) | [结果](experiments/02.419-ppu-loader-thread/reports/summary.csv) |
| [02.420 提前一批能否跨平台复现？](experiments/02.420-ddp-loader-thread-replay/README.md) | [脚本](experiments/02.420-ddp-loader-thread-replay/scripts/) | [采样](experiments/02.420-ddp-loader-thread-replay/data/) | [结果](experiments/02.420-ddp-loader-thread-replay/reports/summary.csv) |
| [02.421 复用锁页线程能否解决输入等待？](experiments/02.421-ddp-pin-lifetime/README.md) | [脚本](experiments/02.421-ddp-pin-lifetime/scripts/) | [采样](experiments/02.421-ddp-pin-lifetime/data/) | [结果](experiments/02.421-ddp-pin-lifetime/reports/summary.csv) |
| [02.422 两个主机槽够用吗？](experiments/02.422-ddp-pinned-ring/README.md) | [脚本](experiments/02.422-ddp-pinned-ring/scripts/) | [采样](experiments/02.422-ddp-pinned-ring/data/) | [结果](experiments/02.422-ddp-pinned-ring/reports/summary.csv) |
| [02.423 预取深度一，为什么锁页峰值可能远超两批？](experiments/02.423-ddp-host-memory-peaks/README.md) | [脚本](experiments/02.423-ddp-host-memory-peaks/scripts/) | [采样](experiments/02.423-ddp-host-memory-peaks/data/) | [结果](experiments/02.423-ddp-host-memory-peaks/reports/summary.csv) |
| [02.424 一张重卡实时准备数据会拖慢整组吗？](experiments/02.424-ddp-staging-sides/README.md) | [脚本](experiments/02.424-ddp-staging-sides/scripts/) | [采样](experiments/02.424-ddp-staging-sides/data/) | [结果](experiments/02.424-ddp-staging-sides/reports/summary.csv) |

</details>

<details>
<summary>主机预算、打包、预取与负载分配　·　02.425–02.440</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.425 随机采样后先拼普通张量，还是直接写锁页槽？](experiments/02.425-ddp-shuffled-packing/README.md) | [脚本](experiments/02.425-ddp-shuffled-packing/scripts/) | [采样](experiments/02.425-ddp-shuffled-packing/data/) | [结果](experiments/02.425-ddp-shuffled-packing/reports/summary.csv) |
| [02.426 两个节点的工作量相等，够了吗？](experiments/02.426-ddp-balance-host-work/README.md) | [脚本](experiments/02.426-ddp-balance-host-work/scripts/) | [采样](experiments/02.426-ddp-balance-host-work/data/) | [结果](experiments/02.426-ddp-balance-host-work/reports/summary.csv) |
| [02.427 任务出队以后，谁还在用这块内存？](experiments/02.427-ddp-pin-credit/README.md) | [脚本](experiments/02.427-ddp-pin-credit/scripts/) | [采样](experiments/02.427-ddp-pin-credit/data/) | [结果](experiments/02.427-ddp-pin-credit/reports/summary.csv) |
| [02.428 主机队列只有一批，为什么会多占几百 MiB？](experiments/02.428-ppu-credit-horizon/README.md) | [脚本](experiments/02.428-ppu-credit-horizon/scripts/) | [采样](experiments/02.428-ppu-credit-horizon/data/) | [结果](experiments/02.428-ppu-credit-horizon/reports/summary.csv) |
| [02.429 36 步完整窗口内，限两批能否跨平台稳定峰值？](experiments/02.429-ddp-credit-replay/README.md) | [脚本](experiments/02.429-ddp-credit-replay/scripts/) | [采样](experiments/02.429-ddp-credit-replay/data/) | [结果](experiments/02.429-ddp-credit-replay/reports/summary.csv) |
| [02.430 轮换收益是否来自主机复制？](experiments/02.430-ddp-host-policy/README.md) | [脚本](experiments/02.430-ddp-host-policy/scripts/) | [采样](experiments/02.430-ddp-host-policy/data/) | [结果](experiments/02.430-ddp-host-policy/reports/summary.csv) |
| [02.431 卡对轮换会不会总把大批分给同一边？](experiments/02.431-ddp-skew-order/README.md) | [脚本](experiments/02.431-ddp-skew-order/scripts/) | [采样](experiments/02.431-ddp-skew-order/data/) | [结果](experiments/02.431-ddp-skew-order/reports/summary.csv) |
| [02.432 平均准备量完全相同，训练速度一样吗？](experiments/02.432-ddp-host-bursts/README.md) | [脚本](experiments/02.432-ddp-host-bursts/scripts/) | [采样](experiments/02.432-ddp-host-bursts/data/) | [结果](experiments/02.432-ddp-host-bursts/reports/summary.csv) |
| [02.433 直接写锁页槽与重轻轮换能否一起用？](experiments/02.433-ddp-shuffle-balance/README.md) | [脚本](experiments/02.433-ddp-shuffle-balance/scripts/) | [采样](experiments/02.433-ddp-shuffle-balance/data/) | [结果](experiments/02.433-ddp-shuffle-balance/reports/summary.csv) |
| [02.434 两批在途时，最大相邻两批相加就够了吗？](experiments/02.434-ddp-host-credit-model/README.md) | [脚本](experiments/02.434-ddp-host-credit-model/scripts/) | [采样](experiments/02.434-ddp-host-credit-model/data/) | [结果](experiments/02.434-ddp-host-credit-model/reports/summary.csv) |
| [02.435 均值和相邻峰值能否同时降低？](experiments/02.435-ddp-pair-planning/README.md) | [脚本](experiments/02.435-ddp-pair-planning/scripts/) | [采样](experiments/02.435-ddp-pair-planning/data/) | [结果](experiments/02.435-ddp-pair-planning/reports/summary.csv) |
| [02.436 等待传输完成后，活跃计数会立刻下降吗？](experiments/02.436-ddp-host-allocation-trace/README.md) | [脚本](experiments/02.436-ddp-host-allocation-trace/scripts/) | [采样](experiments/02.436-ddp-host-allocation-trace/data/) | [结果](experiments/02.436-ddp-host-allocation-trace/reports/summary.csv) |
| [02.437 两份有效输入不能直接预测锁页计数](experiments/02.437-ddp-size-class-model/README.md) | [脚本](experiments/02.437-ddp-size-class-model/scripts/) | 见课内来源 | [结果](experiments/02.437-ddp-size-class-model/reports/summary.csv) |
| [02.438 限额增至六批后，模型还准吗？](experiments/02.438-ppu-credit-validation/README.md) | [脚本](experiments/02.438-ppu-credit-validation/scripts/) | [采样](experiments/02.438-ppu-credit-validation/data/) | [结果](experiments/02.438-ppu-credit-validation/reports/summary.csv) |
| [02.439 增加排队深度能改善峰值预测吗？](experiments/02.439-ppu-credit-lookahead/README.md) | [脚本](experiments/02.439-ppu-credit-lookahead/scripts/) | [采样](experiments/02.439-ppu-credit-lookahead/data/) | [结果](experiments/02.439-ppu-credit-lookahead/reports/summary.csv) |
| [02.440 两批上限的预测换到 H200 还准吗？](experiments/02.440-ddp-credit-validation/README.md) | [脚本](experiments/02.440-ddp-credit-validation/scripts/) | [采样](experiments/02.440-ddp-credit-validation/data/) | [结果](experiments/02.440-ddp-credit-validation/reports/summary.csv) |

</details>

<details>
<summary>变长批次、锁页池与 CPU 亲和性　·　02.441–02.457</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.441 同样限六批，应该提前几批？](experiments/02.441-ddp-lookahead/README.md) | [脚本](experiments/02.441-ddp-lookahead/scripts/) | [采样](experiments/02.441-ddp-lookahead/data/) | [结果](experiments/02.441-ddp-lookahead/reports/summary.csv) |
| [02.442 同样留 48 MiB，为什么实际用量不同？](experiments/02.442-ddp-host-ends/README.md) | [脚本](experiments/02.442-ddp-host-ends/scripts/) | [采样](experiments/02.442-ddp-host-ends/data/) | [结果](experiments/02.442-ddp-host-ends/reports/summary.csv) |
| [02.443 双端布局还能省内存吗？](experiments/02.443-ddp-variable-ends/README.md) | [脚本](experiments/02.443-ddp-variable-ends/scripts/) | [采样](experiments/02.443-ddp-variable-ends/data/) | [结果](experiments/02.443-ddp-variable-ends/reports/summary.csv) |
| [02.444 每卡总量相同，能否把单数组峰值减半？](experiments/02.444-ddp-reorder-ends/README.md) | [脚本](experiments/02.444-ddp-reorder-ends/scripts/) | [采样](experiments/02.444-ddp-reorder-ends/data/) | [结果](experiments/02.444-ddp-reorder-ends/reports/summary.csv) |
| [02.445 加 6 KiB，为什么峰值多出 64 MiB？](experiments/02.445-ddp-one-row-cliff/README.md) | [脚本](experiments/02.445-ddp-one-row-cliff/scripts/) | [采样](experiments/02.445-ddp-one-row-cliff/data/) | [结果](experiments/02.445-ddp-one-row-cliff/reports/summary.csv) |
| [02.446 如何让全部卡对用 64 MiB 装下相邻两批？](experiments/02.446-ddp-cycle-plan/README.md) | [脚本](experiments/02.446-ddp-cycle-plan/scripts/) | 见课内来源 | [结果](experiments/02.446-ddp-cycle-plan/reports/summary.csv) |
| [02.447 首尾相邻的约束能否在设备上复现？](experiments/02.447-ddp-cycle-check/README.md) | [脚本](experiments/02.447-ddp-cycle-check/scripts/) | [采样](experiments/02.447-ddp-cycle-check/data/) | [结果](experiments/02.447-ddp-cycle-check/reports/summary.csv) |
| [02.448 等待传输完成后，锁页活跃量为什么还没下降？](experiments/02.448-pin-release-probe/README.md) | [脚本](experiments/02.448-pin-release-probe/scripts/) | [采样](experiments/02.448-pin-release-probe/data/) | [结果](experiments/02.448-pin-release-probe/reports/summary.csv) |
| [02.449 在真实 DDP 里核对首窗和无筛选周期](experiments/02.449-ddp-window-probe/README.md) | [脚本](experiments/02.449-ddp-window-probe/scripts/) | [采样](experiments/02.449-ddp-window-probe/data/) | [结果](experiments/02.449-ddp-window-probe/reports/summary.csv) |
| [02.450 锁页首次分配能否代表训练稳态？](experiments/02.450-pin-cold-reuse/README.md) | [脚本](experiments/02.450-pin-cold-reuse/scripts/) | [采样](experiments/02.450-pin-cold-reuse/data/) | [结果](experiments/02.450-pin-cold-reuse/reports/summary.csv) |
| [02.451 保留同一锁页池能否加速真实训练？](experiments/02.451-ddp-persistent-pool/README.md) | [脚本](experiments/02.451-ddp-persistent-pool/scripts/) | [采样](experiments/02.451-ddp-persistent-pool/data/) | [结果](experiments/02.451-ddp-persistent-pool/reports/summary.csv) |
| [02.452 64 MiB 的主机输入应在哪里复制？](experiments/02.452-host-affinity/README.md) | [脚本](experiments/02.452-host-affinity/scripts/) | [采样](experiments/02.452-host-affinity/data/) | [结果](experiments/02.452-host-affinity/reports/summary.csv) |
| [02.453 8 MiB 还能复现复制线程的差别吗？](experiments/02.453-small-host-affinity/README.md) | [脚本](experiments/02.453-small-host-affinity/scripts/) | [采样](experiments/02.453-small-host-affinity/data/) | [结果](experiments/02.453-small-host-affinity/reports/summary.csv) |
| [02.454 复制线程变慢多少会传到训练步时里？](experiments/02.454-ddp-copy-affinity/README.md) | [脚本](experiments/02.454-ddp-copy-affinity/scripts/) | [采样](experiments/02.454-ddp-copy-affinity/data/) | [结果](experiments/02.454-ddp-copy-affinity/reports/summary.csv) |
| [02.455 输入源的初始位置会改变绑核收益吗？](experiments/02.455-ddp-source-affinity/README.md) | [脚本](experiments/02.455-ddp-source-affinity/scripts/) | [采样](experiments/02.455-ddp-source-affinity/data/) | [结果](experiments/02.455-ddp-source-affinity/reports/summary.csv) |
| [02.456 换另一组核心能否复现？](experiments/02.456-affinity-core-holdout/README.md) | [脚本](experiments/02.456-affinity-core-holdout/scripts/) | [采样](experiments/02.456-affinity-core-holdout/data/) | [结果](experiments/02.456-affinity-core-holdout/reports/summary.csv) |
| [02.457 CPU 复制多花 1 ms，训练也会多花 1 ms 吗？](experiments/02.457-host-effect-model/README.md) | [脚本](experiments/02.457-host-effect-model/scripts/) | 见课内来源 | [结果](experiments/02.457-host-effect-model/reports/summary.csv) |

</details>

<details>
<summary>首批、补货顺序与逐卡归因　·　02.458–02.467</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.458 为什么 next 等了一毫秒，设备却没有等这么久？](experiments/02.458-ddp-step-ledger/README.md) | [脚本](experiments/02.458-ddp-step-ledger/scripts/) | [采样](experiments/02.458-ddp-step-ledger/data/) | [结果](experiments/02.458-ddp-step-ledger/reports/summary.csv) |
| [02.459 等下一批，应排在本步的哪个位置？](experiments/02.459-ddp-issue-order/README.md) | [脚本](experiments/02.459-ddp-issue-order/scripts/) | [采样](experiments/02.459-ddp-issue-order/data/) | [结果](experiments/02.459-ddp-issue-order/reports/summary.csv) |
| [02.460 等待时间移到了哪里？](experiments/02.460-ddp-issue-trace/README.md) | [脚本](experiments/02.460-ddp-issue-trace/scripts/) | [采样](experiments/02.460-ddp-issue-trace/data/) | [结果](experiments/02.460-ddp-issue-trace/reports/summary.csv) |
| [02.461 是第一次取下一批拖慢了训练吗？](experiments/02.461-ddp-first-issue/README.md) | [脚本](experiments/02.461-ddp-first-issue/scripts/) | [采样](experiments/02.461-ddp-first-issue/data/) | [结果](experiments/02.461-ddp-first-issue/reports/summary.csv) |
| [02.462 能否让 CPU 先准备，主线程稍后再取？](experiments/02.462-ddp-refill-order/README.md) | [脚本](experiments/02.462-ddp-refill-order/scripts/) | [采样](experiments/02.462-ddp-refill-order/data/) | [结果](experiments/02.462-ddp-refill-order/reports/summary.csv) |
| [02.463 同样两个槽，36 步训练还值得提前排队吗？](experiments/02.463-ddp-long-issue/README.md) | [脚本](experiments/02.463-ddp-long-issue/scripts/) | [采样](experiments/02.463-ddp-long-issue/data/) | [结果](experiments/02.463-ddp-long-issue/reports/summary.csv) |
| [02.464 运行 36 步后，等待还有多少？](experiments/02.464-ddp-long-timeline/README.md) | [脚本](experiments/02.464-ddp-long-timeline/scripts/) | [采样](experiments/02.464-ddp-long-timeline/data/) | [结果](experiments/02.464-ddp-long-timeline/reports/summary.csv) |
| [02.465 四步的短窗是否复现长窗排序？](experiments/02.465-ddp-short-issue/README.md) | [脚本](experiments/02.465-ddp-short-issue/scripts/) | [采样](experiments/02.465-ddp-short-issue/data/) | [结果](experiments/02.465-ddp-short-issue/reports/summary.csv) |
| [02.466 从 12 步外推到 4 步和 36 步](experiments/02.466-ddp-horizon-model/README.md) | [脚本](experiments/02.466-ddp-horizon-model/scripts/) | 见课内来源 | [结果](experiments/02.466-ddp-horizon-model/reports/summary.csv) |
| [02.467 每段都取慢卡，加起来会多算多少？](experiments/02.467-ddp-rank-attribution/README.md) | [脚本](experiments/02.467-ddp-rank-attribution/scripts/) | 见课内来源 | [结果](experiments/02.467-ddp-rank-attribution/reports/summary.csv) |

</details>

</details>

<details>
<summary><strong>08　DDP、梯度同步与微批</strong>　·　54 课</summary>

<details>
<summary>分桶、扩展、梯度累积与压缩　·　02.320–02.321、02.323–02.327、02.524–02.526</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.320 分桶上限与重建后布局](experiments/02.320-ddp-buckets/README.md) | [脚本](experiments/02.320-ddp-buckets/scripts/) | [采样](experiments/02.320-ddp-buckets/data/) | [结果](experiments/02.320-ddp-buckets/reports/summary.csv) |
| [02.321 怎样读 DDP 的强弱扩展](experiments/02.321-ddp-scaling/README.md) | [脚本](experiments/02.321-ddp-scaling/scripts/) | [采样](experiments/02.321-ddp-scaling/data/) | [结果](experiments/02.321-ddp-scaling/reports/) |
| [02.323 只在最后一个微批同步，能省下多少时间？](experiments/02.323-ddp-accumulation/README.md) | [脚本](experiments/02.323-ddp-accumulation/scripts/) | [采样](experiments/02.323-ddp-accumulation/data/) | [结果](experiments/02.323-ddp-accumulation/reports/summary.csv) |
| [02.324 压缩 DDP 梯度能否加速整步？](experiments/02.324-ddp-compression/README.md) | [脚本](experiments/02.324-ddp-compression/scripts/) | [采样](experiments/02.324-ddp-compression/data/) | [结果](experiments/02.324-ddp-compression/reports/summary.csv) |
| [02.325 no_sync 多出的 64 MiB 去了哪里？](experiments/02.325-ddp-bucket-storage/README.md) | [脚本](experiments/02.325-ddp-bucket-storage/scripts/) | [采样](experiments/02.325-ddp-bucket-storage/data/) | [结果](experiments/02.325-ddp-bucket-storage/reports/summary.csv) |
| [02.326 先除还是后除影响 FP16 通信精度吗？](experiments/02.326-ddp-scaling-order/README.md) | [脚本](experiments/02.326-ddp-scaling-order/scripts/) | [采样](experiments/02.326-ddp-scaling-order/data/) | [结果](experiments/02.326-ddp-scaling-order/reports/summary.csv) |
| [02.327 有效 token 数不等时怎样累积梯度？](experiments/02.327-ddp-weighting/README.md) | [脚本](experiments/02.327-ddp-weighting/scripts/) | [采样](experiments/02.327-ddp-weighting/data/) | [结果](experiments/02.327-ddp-weighting/reports/summary.csv) |
| [02.524 梯度少传一半，DDP 整步能快多少？](experiments/02.524-ddp-wire-precision/README.md) | [脚本](experiments/02.524-ddp-wire-precision/scripts/) | [采样](experiments/02.524-ddp-wire-precision/data/) | [速度比](experiments/02.524-ddp-wire-precision/reports/cpu/ratios.csv) · [数值误差](experiments/02.524-ddp-wire-precision/reports/cpu/timings.csv) |
| [02.525 H200 单双机 DDP 梯度压缩实测](experiments/02.525-ddp-scale/README.md) | [脚本](experiments/02.525-ddp-scale/scripts/) | [采样](experiments/02.525-ddp-scale/data/) | [结果](experiments/02.525-ddp-scale/reports/summary.csv) |
| [02.526 梯度压缩开销拆解](experiments/02.526-ddp-compression-cost/README.md) | [脚本](experiments/02.526-ddp-compression-cost/scripts/) | [采样](experiments/02.526-ddp-compression-cost/data/) | [结果](experiments/02.526-ddp-compression-cost/reports/summary.csv) |

</details>

<details>
<summary>不等长微批、归一化、合并与裁剪　·　02.364–02.374</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.364 两次微批之间交换重卡，放在哪个同步边界才有效？](experiments/02.364-ddp-unequal-accum/README.md) | [脚本](experiments/02.364-ddp-unequal-accum/scripts/) | [采样](experiments/02.364-ddp-unequal-accum/data/) | [结果](experiments/02.364-ddp-unequal-accum/reports/summary.csv) |
| [02.365 更新误差不大，也可能给样本算错了权重](experiments/02.365-ddp-denominators/README.md) | [脚本](experiments/02.365-ddp-denominators/scripts/) | [采样](experiments/02.365-ddp-denominators/data/) | [结果](experiments/02.365-ddp-denominators/reports/summary.csv) |
| [02.366 只看前面排了几步，能否改善预测？](experiments/02.366-ddp-overlap-prediction/README.md) | [脚本](experiments/02.366-ddp-overlap-prediction/scripts/) | [采样](experiments/02.366-ddp-overlap-prediction/data/) | [结果](experiments/02.366-ddp-overlap-prediction/reports/summary.csv) |
| [02.367 两批都已驻留本卡，合成一次前后向能省多少？](experiments/02.367-ddp-local-merge/README.md) | [脚本](experiments/02.367-ddp-local-merge/scripts/) | [采样](experiments/02.367-ddp-local-merge/data/) | [结果](experiments/02.367-ddp-local-merge/reports/summary.csv) |
| [02.368 错误分母在数据分布不均时会怎样？](experiments/02.368-ddp-data-bias/README.md) | [脚本](experiments/02.368-ddp-data-bias/scripts/) | [采样](experiments/02.368-ddp-data-bias/data/) | [结果](experiments/02.368-ddp-data-bias/reports/summary.csv) |
| [02.369 一个 8 字节计数能影响多少吞吐？](experiments/02.369-ddp-count-reduce/README.md) | [脚本](experiments/02.369-ddp-count-reduce/scripts/) | [采样](experiments/02.369-ddp-count-reduce/data/) | [结果](experiments/02.369-ddp-count-reduce/reports/summary.csv) |
| [02.370 错误分母会改变梯度方向吗？](experiments/02.370-ddp-bias-trajectory/README.md) | [脚本](experiments/02.370-ddp-bias-trajectory/scripts/) | [采样](experiments/02.370-ddp-bias-trajectory/data/) | [结果](experiments/02.370-ddp-bias-trajectory/reports/summary.csv) |
| [02.371 谁在支付合并微批的显存费用？](experiments/02.371-ddp-merge-memory/README.md) | [脚本](experiments/02.371-ddp-merge-memory/scripts/) | [采样](experiments/02.371-ddp-merge-memory/data/) | [结果](experiments/02.371-ddp-merge-memory/reports/summary.csv) |
| [02.372 为什么全零梯度还会让 AdamW 修改权重？](experiments/02.372-ddp-empty-update/README.md) | [脚本](experiments/02.372-ddp-empty-update/scripts/) | [采样](experiments/02.372-ddp-empty-update/data/) | [结果](experiments/02.372-ddp-empty-update/reports/summary.csv) |
| [02.373 在哪一个单位下裁剪梯度？](experiments/02.373-ddp-clip-order/README.md) | [脚本](experiments/02.373-ddp-clip-order/scripts/) | [采样](experiments/02.373-ddp-clip-order/data/) | [结果](experiments/02.373-ddp-clip-order/reports/summary.csv) |
| [02.374 反传后再除分母，要付出多少时间？](experiments/02.374-ddp-clip-training/README.md) | [脚本](experiments/02.374-ddp-clip-training/scripts/) | [采样](experiments/02.374-ddp-clip-training/data/) | [结果](experiments/02.374-ddp-clip-training/reports/summary.csv) |

</details>

<details>
<summary>通信桶流水线、事件与尾部等待　·　02.468–02.479、02.527–02.529</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.468 换一条供数路径，分桶收益还剩多少？](experiments/02.468-ddp-bucket-pipeline/README.md) | [脚本](experiments/02.468-ddp-bucket-pipeline/scripts/) | [采样](experiments/02.468-ddp-bucket-pipeline/data/) | [结果](experiments/02.468-ddp-bucket-pipeline/reports/summary.csv) |
| [02.469 反向区间能解释单桶收益吗？](experiments/02.469-ddp-bucket-events/README.md) | [脚本](experiments/02.469-ddp-bucket-events/scripts/) | [采样](experiments/02.469-ddp-bucket-events/data/) | [结果](experiments/02.469-ddp-bucket-events/reports/summary.csv) |
| [02.470 通信钩子本身有多贵？](experiments/02.470-ddp-hook-controls/README.md) | [脚本](experiments/02.470-ddp-hook-controls/scripts/) | [采样](experiments/02.470-ddp-hook-controls/data/) | [结果](experiments/02.470-ddp-hook-controls/reports/summary.csv) |
| [02.471 首桶就绪早，整步会更快吗？](experiments/02.471-ddp-bucket-timeline/README.md) | [脚本](experiments/02.471-ddp-bucket-timeline/scripts/) | [采样](experiments/02.471-ddp-bucket-timeline/data/) | [结果](experiments/02.471-ddp-bucket-timeline/reports/summary.csv) |
| [02.472 固定两次归约，把末桶做得越小越好吗？](experiments/02.472-ddp-two-bucket-control/README.md) | [脚本](experiments/02.472-ddp-two-bucket-control/scripts/) | [采样](experiments/02.472-ddp-two-bucket-control/data/) | [结果](experiments/02.472-ddp-two-bucket-control/reports/summary.csv) |
| [02.473 最小的末桶为什么还会等？](experiments/02.473-ddp-two-bucket-timeline/README.md) | [脚本](experiments/02.473-ddp-two-bucket-timeline/scripts/) | [采样](experiments/02.473-ddp-two-bucket-timeline/data/) | [结果](experiments/02.473-ddp-two-bucket-timeline/reports/summary.csv) |
| [02.474 36 步原生训练能复现单桶收益吗？](experiments/02.474-ddp-bucket-holdout/README.md) | [脚本](experiments/02.474-ddp-bucket-holdout/scripts/) | [采样](experiments/02.474-ddp-bucket-holdout/data/) | [结果](experiments/02.474-ddp-bucket-holdout/reports/summary.csv) |
| [02.475 为什么末桶等待变长，反向反而变快？](experiments/02.475-ddp-tail-accounting/README.md) | [脚本](experiments/02.475-ddp-tail-accounting/scripts/) | 见课内来源 | [结果](experiments/02.475-ddp-tail-accounting/reports/summary.csv) |
| [02.476 一次标定能还原原生速度吗？](experiments/02.476-ddp-hook-calibration/README.md) | [脚本](experiments/02.476-ddp-hook-calibration/scripts/) | 见课内来源 | [结果](experiments/02.476-ddp-hook-calibration/reports/summary.csv) |
| [02.477 48+16 能直接胜过单桶吗？](experiments/02.477-ddp-neighbor-holdout/README.md) | [脚本](experiments/02.477-ddp-neighbor-holdout/scripts/) | [采样](experiments/02.477-ddp-neighbor-holdout/data/) | [结果](experiments/02.477-ddp-neighbor-holdout/reports/summary.csv) |
| [02.478 训练行数变化后还应选同一个桶吗？](experiments/02.478-ddp-bucket-rows/README.md) | [脚本](experiments/02.478-ddp-bucket-rows/scripts/) | [采样](experiments/02.478-ddp-bucket-rows/data/) | [结果](experiments/02.478-ddp-bucket-rows/reports/summary.csv) |
| [02.479 每卡多算一些，首桶就能及时完成吗？](experiments/02.479-ddp-row-timeline/README.md) | [脚本](experiments/02.479-ddp-row-timeline/scripts/) | [采样](experiments/02.479-ddp-row-timeline/data/) | [结果](experiments/02.479-ddp-row-timeline/reports/summary.csv) |
| [02.527 最后一个通信回调结束，权重就更新了吗？](experiments/02.527-ddp-update-timeline/README.md) | [脚本](experiments/02.527-ddp-update-timeline/scripts/) | 见课内来源 | [结果](experiments/02.527-ddp-update-timeline/reports/summary.csv) |
| [02.528 单机八卡对照梯度回调与参数更新](experiments/02.528-ddp-single-node/README.md) | [脚本](experiments/02.528-ddp-single-node/scripts/) | [采样](experiments/02.528-ddp-single-node/data/) | [对照图](experiments/02.528-ddp-single-node/reports/comparison.svg) · [统计](experiments/02.528-ddp-single-node/reports/summary.csv) |
| [02.529 用 Nsight Systems 拆开 SGD 更新区间](experiments/02.529-ddp-nsys/README.md) | [脚本](experiments/02.529-ddp-nsys/scripts/) | [采样](experiments/02.529-ddp-nsys/data/) | [结果](experiments/02.529-ddp-nsys/reports/summary.csv) |

</details>

<details>
<summary>反向顺序、桶选择与跨形状复验　·　02.480–02.485</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.480 把大微批放到最后，能多隐藏一些通信吗？](experiments/02.480-ddp-microbatch-order/README.md) | [脚本](experiments/02.480-ddp-microbatch-order/scripts/) | [采样](experiments/02.480-ddp-microbatch-order/data/) | [结果](experiments/02.480-ddp-microbatch-order/reports/summary.csv) |
| [02.481 首桶不再积压，为什么整步还没变快？](experiments/02.481-ddp-last-backward/README.md) | [脚本](experiments/02.481-ddp-last-backward/scripts/) | [采样](experiments/02.481-ddp-last-backward/data/) | [结果](experiments/02.481-ddp-last-backward/reports/summary.csv) |
| [02.482 优先调微批顺序，还是少做一次同步？](experiments/02.482-ddp-sync-order/README.md) | [脚本](experiments/02.482-ddp-sync-order/scripts/) | [采样](experiments/02.482-ddp-sync-order/data/) | [结果](experiments/02.482-ddp-sync-order/reports/summary.csv) |
| [02.483 三段微批能把末段影响单独分离吗？](experiments/02.483-ddp-three-microbatches/README.md) | [脚本](experiments/02.483-ddp-three-microbatches/scripts/) | [采样](experiments/02.483-ddp-three-microbatches/data/) | [结果](experiments/02.483-ddp-three-microbatches/reports/summary.csv) |
| [02.484 用最短末桶等待来选配置，代价有多大？](experiments/02.484-ddp-bucket-selection/README.md) | [脚本](experiments/02.484-ddp-bucket-selection/scripts/) | 见课内来源 | [结果](experiments/02.484-ddp-bucket-selection/reports/summary.csv) |
| [02.485 如何识别很稳定但无法迁移的小收益？](experiments/02.485-ddp-order-transfer/README.md) | [脚本](experiments/02.485-ddp-order-transfer/scripts/) | 见课内来源 | [结果](experiments/02.485-ddp-order-transfer/reports/summary.csv) |

</details>

<details>
<summary>首次同步、选择性同步与更新校验　·　02.508–02.519</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.508 从空梯度起步，稳态估计还能直接套用吗？](experiments/02.508-ddp-empty-window/README.md) | [脚本](experiments/02.508-ddp-empty-window/scripts/) | [采样](experiments/02.508-ddp-empty-window/data/) | [结果](experiments/02.508-ddp-empty-window/reports/summary.csv) |
| [02.509 只多一次同步，能不能省下首步的梯度空间？](experiments/02.509-ddp-first-sync/README.md) | [脚本](experiments/02.509-ddp-first-sync/scripts/) | [采样](experiments/02.509-ddp-first-sync/data/) | [结果](experiments/02.509-ddp-first-sync/reports/summary.csv) |
| [02.510 用底层存储验证首步复用，排查计数器误读](experiments/02.510-ddp-first-sync-trace/README.md) | [脚本](experiments/02.510-ddp-first-sync-trace/scripts/) | [采样](experiments/02.510-ddp-first-sync-trace/data/) | [结果](experiments/02.510-ddp-first-sync-trace/reports/summary.csv) |
| [02.511 给定 260 MiB 额外预算，哪种同步策略更合适？](experiments/02.511-ddp-sync-audit/README.md) | [脚本](experiments/02.511-ddp-sync-audit/scripts/) | 见课内来源 | [结果](experiments/02.511-ddp-sync-audit/reports/summary.csv) |
| [02.512 一次同步反向到底归约几个桶？](experiments/02.512-ddp-reduction-count/README.md) | [脚本](experiments/02.512-ddp-reduction-count/scripts/) | [采样](experiments/02.512-ddp-reduction-count/data/) | [结果](experiments/02.512-ddp-reduction-count/reports/summary.csv) |
| [02.513 缩小切分集合，换种子后结论还稳吗？](experiments/02.513-ddp-short-control/README.md) | [脚本](experiments/02.513-ddp-short-control/scripts/) | [采样](experiments/02.513-ddp-short-control/data/) | [结果](experiments/02.513-ddp-short-control/reports/summary.csv) |
| [02.514 把窗口延长到 48 步，吞吐结论是否改变？](experiments/02.514-ddp-long-control/README.md) | [脚本](experiments/02.514-ddp-long-control/scripts/) | [采样](experiments/02.514-ddp-long-control/data/) | [结果](experiments/02.514-ddp-long-control/reports/summary.csv) |
| [02.515 第一步只同步第一段和末段，够不够？](experiments/02.515-ddp-selective-sync/README.md) | [脚本](experiments/02.515-ddp-selective-sync/scripts/) | [采样](experiments/02.515-ddp-selective-sync/data/) | [结果](experiments/02.515-ddp-selective-sync/reports/summary.csv) |
| [02.516 分段翻倍后，额外同步次数也翻倍吗？](experiments/02.516-ddp-selective-count/README.md) | [脚本](experiments/02.516-ddp-selective-count/scripts/) | [采样](experiments/02.516-ddp-selective-count/data/) | [结果](experiments/02.516-ddp-selective-count/reports/summary.csv) |
| [02.517 微批数只试 2、4、8 会错过什么？](experiments/02.517-ddp-split-budget/README.md) | [脚本](experiments/02.517-ddp-split-budget/scripts/) | [采样](experiments/02.517-ddp-split-budget/data/) | [结果](experiments/02.517-ddp-split-budget/reports/summary.csv) |
| [02.518 首步多做一次归约，每步代价就能测出四分之一吗？](experiments/02.518-ddp-amortization/README.md) | [脚本](experiments/02.518-ddp-amortization/scripts/) | 见课内来源 | [结果](experiments/02.518-ddp-amortization/reports/summary.csv) |
| [02.519 净更新误差需要分策略和种子看](experiments/02.519-ddp-update-audit/README.md) | [脚本](experiments/02.519-ddp-update-audit/scripts/) | 见课内来源 | [结果](experiments/02.519-ddp-update-audit/reports/summary.csv) |

</details>

</details>

<details>
<summary><strong>09　显存、检查点与动态负载</strong>　·　59 课</summary>

<details>
<summary>激活重计算、反向峰值与损失函数　·　02.375–02.387</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.375 激活重算并非切得越细越省](experiments/02.375-ddp-checkpoint-budget/README.md) | [脚本](experiments/02.375-ddp-checkpoint-budget/scripts/) | [采样](experiments/02.375-ddp-checkpoint-budget/data/) | [结果](experiments/02.375-ddp-checkpoint-budget/reports/summary.csv) |
| [02.376 同样重算 8 层，放在哪一端？](experiments/02.376-ddp-checkpoint-placement/README.md) | [脚本](experiments/02.376-ddp-checkpoint-placement/scripts/) | [采样](experiments/02.376-ddp-checkpoint-placement/data/) | [结果](experiments/02.376-ddp-checkpoint-placement/reports/summary.csv) |
| [02.377 分段重算的两个峰值](experiments/02.377-ddp-memory-model/README.md) | [脚本](experiments/02.377-ddp-memory-model/scripts/) | 见课内来源 | [结果](experiments/02.377-ddp-memory-model/reports/summary.csv) |
| [02.378 总量预测很准，峰值阶段却判错了](experiments/02.378-ddp-checkpoint-phases/README.md) | [脚本](experiments/02.378-ddp-checkpoint-phases/scripts/) | [采样](experiments/02.378-ddp-checkpoint-phases/data/) | [结果](experiments/02.378-ddp-checkpoint-phases/reports/summary.csv) |
| [02.379 损失反传与网络重算各占多少？](experiments/02.379-ddp-backward-peaks/README.md) | [脚本](experiments/02.379-ddp-backward-peaks/scripts/) | [采样](experiments/02.379-ddp-backward-peaks/data/) | [结果](experiments/02.379-ddp-backward-peaks/reports/summary.csv) |
| [02.380 损失反向省下 56 MiB，整步能省多少？](experiments/02.380-ddp-loss-paths/README.md) | [脚本](experiments/02.380-ddp-loss-paths/scripts/) | [采样](experiments/02.380-ddp-loss-paths/data/) | [结果](experiments/02.380-ddp-loss-paths/reports/summary.csv) |
| [02.381 连续训练能否重现单步的显存收益？](experiments/02.381-ddp-loss-training/README.md) | [脚本](experiments/02.381-ddp-loss-training/scripts/) | [采样](experiments/02.381-ddp-loss-training/data/) | [结果](experiments/02.381-ddp-loss-training/reports/summary.csv) |
| [02.382 把预测提早释放，为什么没有降低整步峰值？](experiments/02.382-ddp-loss-lifetime/README.md) | [脚本](experiments/02.382-ddp-loss-lifetime/scripts/) | [采样](experiments/02.382-ddp-loss-lifetime/data/) | [结果](experiments/02.382-ddp-loss-lifetime/reports/summary.csv) |
| [02.383 稳定减少 56 MiB，并不保证每步更快](experiments/02.383-ddp-loss-window/README.md) | [脚本](experiments/02.383-ddp-loss-window/scripts/) | [采样](experiments/02.383-ddp-loss-window/data/) | [结果](experiments/02.383-ddp-loss-window/reports/summary.csv) |
| [02.384 改变行数和宽度后，峰值还能算准吗？](experiments/02.384-ddp-peak-prediction/README.md) | [脚本](experiments/02.384-ddp-peak-prediction/scripts/) | 见课内来源 | [结果](experiments/02.384-ddp-peak-prediction/reports/summary.csv) |
| [02.385 只改变重卡行数](experiments/02.385-ddp-holdout-rows/README.md) | [脚本](experiments/02.385-ddp-holdout-rows/scripts/) | [采样](experiments/02.385-ddp-holdout-rows/data/) | [结果](experiments/02.385-ddp-holdout-rows/reports/summary.csv) |
| [02.386 更宽的模型开始显出平台差异](experiments/02.386-ddp-holdout-width/README.md) | [脚本](experiments/02.386-ddp-holdout-width/scripts/) | [采样](experiments/02.386-ddp-holdout-width/data/) | [结果](experiments/02.386-ddp-holdout-width/reports/summary.csv) |
| [02.387 让省下的显存换来更少的重算](experiments/02.387-ddp-joint-budget/README.md) | [脚本](experiments/02.387-ddp-joint-budget/scripts/) | [采样](experiments/02.387-ddp-joint-budget/data/) | [结果](experiments/02.387-ddp-joint-budget/reports/summary.csv) |

</details>

<details>
<summary>分配器、权重和激活显存　·　02.388–02.399</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.388 4.5 MiB 权重总是占用 5 MiB 吗？](experiments/02.388-ppu-weight-allocation/README.md) | [脚本](experiments/02.388-ppu-weight-allocation/scripts/) | [采样](experiments/02.388-ppu-weight-allocation/data/) | [结果](experiments/02.388-ppu-weight-allocation/reports/summary.csv) |
| [02.389 PPU 多出的 5.5 MiB 在哪里？](experiments/02.389-ddp-weight-ledger/README.md) | [脚本](experiments/02.389-ddp-weight-ledger/scripts/) | [采样](experiments/02.389-ddp-weight-ledger/data/) | [结果](experiments/02.389-ddp-weight-ledger/reports/summary.csv) |
| [02.390 事先准备合适大小的空闲块有用吗？](experiments/02.390-ddp-allocator-history/README.md) | [脚本](experiments/02.390-ddp-allocator-history/scripts/) | [采样](experiments/02.390-ddp-allocator-history/data/) | [结果](experiments/02.390-ddp-allocator-history/reports/summary.csv) |
| [02.391 宽度 1280 时，仅核对权重失效](experiments/02.391-ddp-allocator-width/README.md) | [脚本](experiments/02.391-ddp-allocator-width/scripts/) | [采样](experiments/02.391-ddp-allocator-width/data/) | [结果](experiments/02.391-ddp-allocator-width/reports/summary.csv) |
| [02.392 预算 360 MiB，重算几层？](experiments/02.392-ddp-prefix-budget/README.md) | [脚本](experiments/02.392-ddp-prefix-budget/scripts/) | [采样](experiments/02.392-ddp-prefix-budget/data/) | [结果](experiments/02.392-ddp-prefix-budget/reports/summary.csv) |
| [02.393 同样 360 MiB，训练中动态决定重算层数](experiments/02.393-ddp-dynamic-prefix/README.md) | [脚本](experiments/02.393-ddp-dynamic-prefix/scripts/) | [采样](experiments/02.393-ddp-dynamic-prefix/data/) | [结果](experiments/02.393-ddp-dynamic-prefix/reports/summary.csv) |
| [02.394 总重算量减少 89%，PPU 步时为什么几乎不变？](experiments/02.394-ddp-heavy-ranks/README.md) | [脚本](experiments/02.394-ddp-heavy-ranks/scripts/) | [采样](experiments/02.394-ddp-heavy-ranks/data/) | [结果](experiments/02.394-ddp-heavy-ranks/reports/summary.csv) |
| [02.395 额外 31 MiB 对应哪些激活？](experiments/02.395-ddp-activation-ledger/README.md) | [脚本](experiments/02.395-ddp-activation-ledger/scripts/) | [采样](experiments/02.395-ddp-activation-ledger/data/) | [结果](experiments/02.395-ddp-activation-ledger/reports/summary.csv) |
| [02.396 6400 行时还有约 3 MiB 没算到](experiments/02.396-ddp-activation-holdout/README.md) | [脚本](experiments/02.396-ddp-activation-holdout/scripts/) | [采样](experiments/02.396-ddp-activation-holdout/data/) | [结果](experiments/02.396-ddp-activation-holdout/reports/summary.csv) |
| [02.397 轻卡省下的时间去了哪里？](experiments/02.397-ddp-rank-phases/README.md) | [脚本](experiments/02.397-ddp-rank-phases/scripts/) | [采样](experiments/02.397-ddp-rank-phases/data/) | [结果](experiments/02.397-ddp-rank-phases/reports/summary.csv) |
| [02.398 额外的 3 MiB 与 FP32 残差分配相符](experiments/02.398-ppu-residual-allocation/README.md) | [脚本](experiments/02.398-ppu-residual-allocation/scripts/) | [采样](experiments/02.398-ppu-residual-allocation/data/) | [结果](experiments/02.398-ppu-residual-allocation/reports/summary.csv) |
| [02.399 H200 也能用相同的分配差解释吗？](experiments/02.399-ddp-residual-replay/README.md) | [脚本](experiments/02.399-ddp-residual-replay/scripts/) | [采样](experiments/02.399-ddp-residual-replay/data/) | [结果](experiments/02.399-ddp-residual-replay/reports/summary.csv) |

</details>

<details>
<summary>节点内外负载重分配与元数据　·　02.400–02.412</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.400 真的把行搬到轻卡上](experiments/02.400-ddp-row-redistribution/README.md) | [脚本](experiments/02.400-ddp-row-redistribution/scripts/) | [采样](experiments/02.400-ddp-row-redistribution/data/) | [结果](experiments/02.400-ddp-row-redistribution/reports/summary.csv) |
| [02.401 换成跨节点搬运](experiments/02.401-ddp-cross-redistribution/README.md) | [脚本](experiments/02.401-ddp-cross-redistribution/scripts/) | [采样](experiments/02.401-ddp-cross-redistribution/data/) | [结果](experiments/02.401-ddp-cross-redistribution/reports/summary.csv) |
| [02.402 多搬多少行才有稳定收益？](experiments/02.402-ddp-imbalance-sweep/README.md) | [脚本](experiments/02.402-ddp-imbalance-sweep/scripts/) | [采样](experiments/02.402-ddp-imbalance-sweep/data/) | [结果](experiments/02.402-ddp-imbalance-sweep/reports/summary.csv) |
| [02.403 刚超过显存预算时，跨机搬运值得吗？](experiments/02.403-ddp-cross-sweep/README.md) | [脚本](experiments/02.403-ddp-cross-sweep/scripts/) | [采样](experiments/02.403-ddp-cross-sweep/data/) | [结果](experiments/02.403-ddp-cross-sweep/reports/summary.csv) |
| [02.404 双向各 72 MiB 会比单向 144 MiB 更快吗？](experiments/02.404-ddp-direction/README.md) | [脚本](experiments/02.404-ddp-direction/scripts/) | [采样](experiments/02.404-ddp-direction/data/) | [结果](experiments/02.404-ddp-direction/reports/summary.csv) |
| [02.405 加速来自分片均衡还是省去重算？](experiments/02.405-ddp-unbounded-baseline/README.md) | [脚本](experiments/02.405-ddp-unbounded-baseline/scripts/) | [采样](experiments/02.405-ddp-unbounded-baseline/data/) | [结果](experiments/02.405-ddp-unbounded-baseline/reports/summary.csv) |
| [02.406 少搬一点能更快吗？](experiments/02.406-ddp-partial-balance/README.md) | [脚本](experiments/02.406-ddp-partial-balance/scripts/) | [采样](experiments/02.406-ddp-partial-balance/data/) | [结果](experiments/02.406-ddp-partial-balance/reports/summary.csv) |
| [02.407 同样的行数分布，错峰会改变收益吗？](experiments/02.407-ddp-dynamic-redistribution/README.md) | [脚本](experiments/02.407-ddp-dynamic-redistribution/scripts/) | [采样](experiments/02.407-ddp-dynamic-redistribution/data/) | [结果](experiments/02.407-ddp-dynamic-redistribution/reports/summary.csv) |
| [02.408 用静态整步时间预测动态分片](experiments/02.408-ddp-dynamic-predict/README.md) | [脚本](experiments/02.408-ddp-dynamic-predict/scripts/) | 见课内来源 | [结果](experiments/02.408-ddp-dynamic-predict/reports/summary.csv) |
| [02.409 每步取回一个计数要花多久？](experiments/02.409-ppu-row-metadata/README.md) | [脚本](experiments/02.409-ppu-row-metadata/scripts/) | [采样](experiments/02.409-ppu-row-metadata/data/) | [结果](experiments/02.409-ppu-row-metadata/reports/summary.csv) |
| [02.410 预知 12 步长度能节省多少时间？](experiments/02.410-ddp-metadata-replay/README.md) | [脚本](experiments/02.410-ddp-metadata-replay/scripts/) | [采样](experiments/02.410-ddp-metadata-replay/data/) | [结果](experiments/02.410-ddp-metadata-replay/reports/summary.csv) |
| [02.411 留约 16 MiB 余量可以守住显存预算吗？](experiments/02.411-ddp-guarded-schedule/README.md) | [脚本](experiments/02.411-ddp-guarded-schedule/scripts/) | [采样](experiments/02.411-ddp-guarded-schedule/data/) | [结果](experiments/02.411-ddp-guarded-schedule/reports/summary.csv) |
| [02.412 主机等了 2.7 ms，为什么整步只慢约 0.12 ms？](experiments/02.412-ddp-metadata-stalls/README.md) | [脚本](experiments/02.412-ddp-metadata-stalls/scripts/) | [采样](experiments/02.412-ddp-metadata-stalls/data/) | [结果](experiments/02.412-ddp-metadata-stalls/reports/summary.csv) |

</details>

<details>
<summary>微批切分、梯度生命周期与峰值　·　02.487–02.500</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.487 最大微批一样大，显存就一样吗？](experiments/02.487-ddp-staged-microbatches/README.md) | [脚本](experiments/02.487-ddp-staged-microbatches/scripts/) | [采样](experiments/02.487-ddp-staged-microbatches/data/) | [结果](experiments/02.487-ddp-staged-microbatches/reports/summary.csv) |
| [02.488 为什么打开梯度桶视图还不够？](experiments/02.488-ddp-gradient-storage/README.md) | [脚本](experiments/02.488-ddp-gradient-storage/scripts/) | [采样](experiments/02.488-ddp-gradient-storage/data/) | [结果](experiments/02.488-ddp-gradient-storage/reports/summary.csv) |
| [02.489 第一段反向结束时，梯度放在哪里？](experiments/02.489-ddp-grad-lifetime/README.md) | [脚本](experiments/02.489-ddp-grad-lifetime/scripts/) | [采样](experiments/02.489-ddp-grad-lifetime/data/) | [结果](experiments/02.489-ddp-grad-lifetime/reports/summary.csv) |
| [02.490 梯度视图已就位时，均分两段能省多少？](experiments/02.490-ddp-preserved-views/README.md) | [脚本](experiments/02.490-ddp-preserved-views/scripts/) | [采样](experiments/02.490-ddp-preserved-views/data/) | [结果](experiments/02.490-ddp-preserved-views/reports/summary.csv) |
| [02.491 总共 4096 行，两段平分最省显存吗？](experiments/02.491-ddp-split-sweep/README.md) | [脚本](experiments/02.491-ddp-split-sweep/scripts/) | [采样](experiments/02.491-ddp-split-sweep/data/) | [结果](experiments/02.491-ddp-split-sweep/reports/summary.csv) |
| [02.492 2516 行是实测最省的吗？](experiments/02.492-ddp-split-holdout/README.md) | [脚本](experiments/02.492-ddp-split-holdout/scripts/) | [采样](experiments/02.492-ddp-split-holdout/data/) | [结果](experiments/02.492-ddp-split-holdout/reports/summary.csv) |
| [02.493 暂停自动循环回收能消除基线漂移吗？](experiments/02.493-ddp-grad-isolation/README.md) | [脚本](experiments/02.493-ddp-grad-isolation/scripts/) | [采样](experiments/02.493-ddp-grad-isolation/data/) | [结果](experiments/02.493-ddp-grad-isolation/reports/summary.csv) |
| [02.494 让首段多算一些，还能节省四段训练的显存吗？](experiments/02.494-ddp-multisplit/README.md) | [脚本](experiments/02.494-ddp-multisplit/scripts/) | [采样](experiments/02.494-ddp-multisplit/data/) | [结果](experiments/02.494-ddp-multisplit/reports/summary.csv) |
| [02.495 加上一份梯度，峰值估算改善多少？](experiments/02.495-ddp-peak-model/README.md) | [脚本](experiments/02.495-ddp-peak-model/scripts/) | 见课内来源 | [结果](experiments/02.495-ddp-peak-model/reports/summary.csv) |
| [02.496 同一个 DDP 实例何时才省 64 MiB？](experiments/02.496-ddp-one-model/README.md) | [脚本](experiments/02.496-ddp-one-model/scripts/) | [采样](experiments/02.496-ddp-one-model/data/) | [结果](experiments/02.496-ddp-one-model/reports/summary.csv) |
| [02.497 70 MiB/千行的模型预测什么？](experiments/02.497-ddp-peak-requests/README.md) | [脚本](experiments/02.497-ddp-peak-requests/scripts/) | [采样](experiments/02.497-ddp-peak-requests/data/) | [结果](experiments/02.497-ddp-peak-requests/reports/summary.csv) |
| [02.498 小增量能否保证小峰值？](experiments/02.498-ddp-no-view-control/README.md) | [脚本](experiments/02.498-ddp-no-view-control/scripts/) | [采样](experiments/02.498-ddp-no-view-control/data/) | [结果](experiments/02.498-ddp-no-view-control/reports/summary.csv) |
| [02.499 窗前释放缓存能消除预测偏差吗？](experiments/02.499-ddp-cache-control/README.md) | [脚本](experiments/02.499-ddp-cache-control/scripts/) | [采样](experiments/02.499-ddp-cache-control/data/) | [结果](experiments/02.499-ddp-cache-control/reports/summary.csv) |
| [02.500 找出比请求尺寸多的那部分](experiments/02.500-ddp-allocation-ledger/README.md) | [脚本](experiments/02.500-ddp-allocation-ledger/scripts/) | [采样](experiments/02.500-ddp-allocation-ledger/data/) | [结果](experiments/02.500-ddp-allocation-ledger/reports/summary.csv) |

</details>

<details>
<summary>分配请求、迁移与留出验证　·　02.501–02.507</summary>

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [02.501 拿掉逐层探针后，公式还能用吗？](experiments/02.501-ddp-request-transfer/README.md) | [脚本](experiments/02.501-ddp-request-transfer/scripts/) | [采样](experiments/02.501-ddp-request-transfer/data/) | [结果](experiments/02.501-ddp-request-transfer/reports/summary.csv) |
| [02.502 换供数方式，最省显存的点还一样吗？](experiments/02.502-ddp-request-sources/README.md) | [脚本](experiments/02.502-ddp-request-sources/scripts/) | [采样](experiments/02.502-ddp-request-sources/data/) | [结果](experiments/02.502-ddp-request-sources/reports/summary.csv) |
| [02.503 单模型分配能否帮助估算带供数的整窗峰值？](experiments/02.503-ddp-peak-transfer-audit/README.md) | [脚本](experiments/02.503-ddp-peak-transfer-audit/scripts/) | 见课内来源 | [结果](experiments/02.503-ddp-peak-transfer-audit/reports/summary.csv) |
| [02.504 只保留七个模型，旧估计还能筛选配置吗？](experiments/02.504-ddp-reduced-set/README.md) | [脚本](experiments/02.504-ddp-reduced-set/scripts/) | [采样](experiments/02.504-ddp-reduced-set/data/) | [结果](experiments/02.504-ddp-reduced-set/reports/summary.csv) |
| [02.505 同种子、同样本，换一组共存配置](experiments/02.505-ddp-full-control/README.md) | [脚本](experiments/02.505-ddp-full-control/scripts/) | [采样](experiments/02.505-ddp-full-control/data/) | [结果](experiments/02.505-ddp-full-control/reports/summary.csv) |
| [02.506 最坏低估只有 2.25 MiB 吗？](experiments/02.506-ddp-unseen-cuts/README.md) | [脚本](experiments/02.506-ddp-unseen-cuts/scripts/) | [采样](experiments/02.506-ddp-unseen-cuts/data/) | [结果](experiments/02.506-ddp-unseen-cuts/reports/summary.csv) |
| [02.507 共用一个候选模型能消除分配历史影响吗？](experiments/02.507-ddp-shared-model/README.md) | [脚本](experiments/02.507-ddp-shared-model/scripts/) | [采样](experiments/02.507-ddp-shared-model/data/) | [结果](experiments/02.507-ddp-shared-model/reports/summary.csv) |

</details>

</details>
<!-- courses:end -->

## 实验回顾

**02.12～02.310 · ZW-M890P 单卡训练**　先看[实验晨报](reports/morning-20261221.md)，再按[逐轮日志](reports/overnight-20261220.md)核对基线、采样和结论。可直接查看[双缓冲时间线](reports/dual-20261220.svg)和[各课次统计](reports/overnight-20261220-r01-598.csv)。

**多卡与输入流水线**　[实验晨报](reports/morning-20261222.md) · [逐轮日志与复验记录](reports/overnight-20261222.md)

## 第一次运行

在仓库根目录执行。使用 Python 3.10+ 和与设备驱动匹配的 PyTorch。ZW-M890P 的 PPU SDK、PyTorch 兼容层与 PCCL 环境见 [02.4](experiments/02.4-ppu-m890p/README.md)。

复算已归档的 CSV 时，建议使用 **CPython 3.10.12**。部分测试会逐字节比较输出，换用 Python 3.12.13 时，浮点数末位差异也会触发失败。例如 02.312 的 `traces.csv` 仅有一项 `comm_us` 相差约 3.55 × 10⁻¹⁵ 微秒，`samples.csv` 和 `summary.csv` 均一致。遇到差异时，先用上述版本复算，再检查具体字段。

```bash
# 无加速卡也能检查计算公式和输出格式
python3.10 -m unittest discover -s tests -v
python experiments/01-gemm/scripts/gemm.py --device cpu --dtype float32 --m 32 --n 64 --k 128 --repeat 3

# 在空闲的 H200 上运行第一课
bash experiments/01-gemm/run.sh
```

[第一课实验说明](experiments/01-gemm/README.md) · [学习路线](docs/roadmap.md) · [实验记录模板](reports/template.md)

新实验在对应课次下保存 scripts、data、reports 和复现说明。runs 仅用于暂存，正式数据脱敏后随脚本和报告提交。跨课分析放在 scripts，公式放在 src，官方参数和来源放在 specs。 可复用的结论、负结果和适用边界统一沉淀到 AiInfraKB，详见[实验与知识归档流程](AGENTS.md)。

新增课程时，在 [课程树脚本](scripts/course_tree.py) 的 TREE 中指定分支，执行 `python3 scripts/course_tree.py`。已有行的资料链接会保留；执行 `python3 scripts/course_tree.py --check` 检查覆盖和重复。

## 离线复算

以下命令仅需要 Python 标准库。第二条从原始采样和规格快照生成对比报告。

```bash
python experiments/02-roofline/scripts/analyze_roofline.py
python scripts/compare_h200.py > experiments/02-roofline/reports/h200-comparison.md
python experiments/02.4-ppu-m890p/scripts/analyze.py
python experiments/02.4-ppu-m890p/scripts/plot.py
```
