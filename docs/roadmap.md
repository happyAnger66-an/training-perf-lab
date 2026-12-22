# 训练优化总纲

**贯穿这门课的问题是，在给定 GPU 数量和显存预算下，怎样让同一个模型更早达到同一验证目标？** 整步吞吐是中间指标。哪怕每一步都快了，如果收敛需要更多步，总训练时间仍可能增加。

[第一次走主线](#第一次走主线) · [按现象排查](#按现象排查) · [你在这里](#你在这里) · [走向大模型训练](#走向大模型训练) · [全部课次与代码](../README.md#实验档案)

![CPU 准备、H2D、前反向、分桶同步和更新之间的依赖](training-map.svg)

从左往右看时间，上下看并行。**A 到 E** 是一次更新里的工作，**F 到 I** 是检查这些工作的四个角度。图里画的是一种可能的同步数据并行（DDP）调度，下一批的准备可以提前。梯度按照桶就绪的顺序归约，最后一桶没有完成时，依赖它的更新只能等。

## 先分清三种优化

| 层次 | 判断方法 | 图中入口 |
|---|---|---|
| 算子快了多少？ | 比较同形状、同精度的耗时。用计算量 ÷ 持续算力、搬运量 ÷ 持续带宽中较大者估计理想下界 | F，回到 B、C、E |
| 一步快了多少？ | 按完成一次参数更新的墙钟时间比较。供数、计算、通信可以并发，沿依赖找到决定结束时间的最长路径 | A–E，检查 G、H |
| 整个任务省了多少？ | 在同一质量门槛下比较总用时。固定卡数时，卡时 = 占用卡数 × 占用小时数 | I，回到 H 做资源选择 |

**例子**　假设每步从 100 ms 降到 80 ms，达标却从 1,000 步变成 1,300 步。忽略启动和额外开销，总时间从 100 s 增到 104 s。单步快了 1.25 倍，完成任务反而慢了 4%。因此看完一项优化，依次问「算子省了多少」「更新提前了吗」「同样质量的任务省时了吗」。

## 第一次走主线

先走下面六站。每站只读「先看」一列，能回答右边的问题就继续。课号记录实验顺序，分支实验用于查证。

| 站 | 先看 | 读完应该能回答 |
|---|---|---|
| 1　看完整一步 | [02.101 单卡训练闭环](../experiments/02.101-ppu-train-baselines/reports/results.md) | 哪段产生梯度，哪段改权重，下一步读什么？ |
| 2　找下一批 | [02.313 取数与双卡联测](../experiments/02.313-loader-allreduce/reports/results.md) | 取数、上传和训练中，谁在等谁？ |
| 3　判断算力上限 | [02 Roofline](../experiments/02-roofline/README.md) | 给定运算量和读写量，哪项先限制速度？ |
| 4　把单卡扩到多卡 | [02.320 DDP 分桶](../experiments/02.320-ddp-buckets/README.md) | 第一个桶何时就绪，最后一个桶会挡住谁？ |
| 5　算重叠的净收益 | [02.523 串行与异步对照](../experiments/02.523-overlap-budget/README.md) | 时间线上看到了重叠，为什么整步仍可能变慢？ |
| 6　验收训练结果 | [02.259 用验证误差判停](../experiments/02.259-ppu-train-relu-stop-guard-2000/reports/results.md) | 同样的质量目标，需要几步、多少时间、多少卡时？ |

**贯穿六站的记录表**　每次改动只记一行。固定模型、数据分布、数值策略和比较口径。变长任务用有效 token，合成 MLP 用行数，跨卡取同步完成的全局工作量。验证和保存只计入未包含在步时里的额外时间。

| 对照变量 | 最慢 rank 的步时 | 全局有效吞吐 | 每卡峰值显存 | 更新偏差 | 达标步数与总耗时 |
|---|---|---|---|---|---|
| 基线 → 候选 | ms/步 | token/s 或行/s | GiB | 相对 L2 | 未跑到目标就标未测 |

## 按图定位

| 图中位置 | 这部分负责什么 | 从概念到实测，按需展开 |
|---|---|---|
| **A　供数** | CPU 读样本、组批，通过 H2D 把数据送进 GPU。下一批与本步可并行 | [02.311 锁页与预取](../experiments/02.311-loader/reports/results.md) → [02.334 worker 数](../experiments/02.334-ddp-loader/README.md) → [02.335 复制流与双槽](../experiments/02.335-ddp-copy-stream/README.md) → [02.414 等待与整步](../experiments/02.414-ddp-prefetch-events/README.md) |
| **B　前向与损失** | 用当前权重算预测和损失，保留反向所需激活 | [01 GEMM 形状](../experiments/01-gemm/README.md) → [02.101 训练基线](../experiments/02.101-ppu-train-baselines/reports/results.md) → [02.102 框架追踪](../experiments/02.102-ppu-train-baselines-trace/reports/results.md) → [02.283 图捕获和首步](../experiments/02.283-ppu-train-relu-start-283/reports/results.md) |
| **C　反向** | 输入梯度 dX 让上一层继续反传，权重梯度 dW 交给通信与更新 | [02.18 累加 dW](../experiments/02.18-ppu-dw/reports/results.md) → [02.26 交付 dX 和 dW](../experiments/02.26-ppu-backward/reports/results.md) → [02.469 反向区间](../experiments/02.469-ddp-bucket-events/README.md) |
| **D　同步** | 把各卡对相同参数的梯度合并。每次启动有代价，晚发又会延长尾部 | [02.320 分桶](../experiments/02.320-ddp-buckets/README.md) → [02.323 累积与末次同步](../experiments/02.323-ddp-accumulation/README.md) → [02.523 重叠](../experiments/02.523-overlap-budget/README.md) → [02.526 压缩](../experiments/02.526-ddp-compression-cost/README.md) |
| **E　更新** | 梯度就绪后按需裁剪，优化器更新状态和权重，开始下一步 | [02.45 梯度范数](../experiments/02.45-ppu-dw-norm/reports/results.md) → [02.100 AdamW 闭环](../experiments/02.100-ppu-adamw-train-trace/reports/results.md) → [02.328 状态分片](../experiments/02.328-adamw-ownership/README.md) → [02.329 分片与通信](../experiments/02.329-flat-optimizer/README.md) |
| **F　算力和访存** | 算子受限于哪类资源，分块、复用和流水线还有多少空间？ | [02 Roofline](../experiments/02-roofline/README.md) → [02.3 手写 GEMM](../experiments/02.3-cuda-gemm/README.md) → [02.8 共享内存](../experiments/02.8-ppu-shared/README.md) → [02.10 多级流水线](../experiments/02.10-ppu-stages/README.md) |
| **G　显存** | 哪些权重、梯度、优化器状态、激活和临时缓冲在峰值时同时存在？ | [02.395 激活明细](../experiments/02.395-ddp-activation-ledger/README.md) → [02.375 激活重算](../experiments/02.375-ddp-checkpoint-budget/README.md) → [02.377 反向双峰](../experiments/02.377-ddp-memory-model/README.md) → [02.487 微批切分](../experiments/02.487-ddp-staged-microbatches/README.md) |
| **H　扩展效率** | 多卡时谁让其他卡等待？固定总工作量看强扩展，固定每卡工作量看弱扩展 | [02.314 拓扑](../experiments/02.314-h200-topology/README.md) → [02.316 跨机通信](../experiments/02.316-multinode/README.md) → [02.321 强弱扩展](../experiments/02.321-ddp-scaling/README.md) → [02.346 慢卡](../experiments/02.346-ddp-straggler/README.md) |
| **I　训练质量** | 保证每个样本的权重和更新方向正确，再检查长期收敛 | [02.327 有效 token 归一化](../experiments/02.327-ddp-weighting/README.md) → [02.519 净更新误差](../experiments/02.519-ddp-update-audit/README.md) → [02.259 判停](../experiments/02.259-ppu-train-relu-stop-guard-2000/reports/results.md) → [02.268 验证集偏差](../experiments/02.268-ppu-train-relu-stop-subset-3600-trace/reports/results.md) |

### 怎样查全部实验

[实验档案](../README.md#实验档案)保留按主题归类的全部课次。**A** 对应「DataLoader、锁页内存与传输」，**B、C** 对应「单卡训练与计算图」及「GPU 内核与访存优化」，**D** 对应「DDP、梯度同步与微批」，**E** 对应「梯度裁剪与优化器」。**F** 从「性能建模与硬件基线」进入，**G** 查「显存、检查点与动态负载」，**H** 查「集合通信与计算重叠」，**I** 查「收敛、长跑与训练启动开销」。每个分支可以分别打开讲解、测量代码、原始采样和结果。

## 按现象排查

先固定一个能复现的输入和基线，再做表中的第一项对照。每次只改一个因素，最后回到同一整步和同一质量目标。

| 现象 | 第一项对照 | 结果决定下一站 |
|---|---|---|
| GPU 在前向之前空着 | 对比预置显存输入和完整的取数、上传路径 | 空档消失去 **A** [02.336 取数与整步](../experiments/02.336-ddp-input-stages/README.md)。仍在空等去 **B** [02.299 提交与异步](../experiments/02.299-ppu-train-relu-async-299/reports/results.md) |
| 单卡很慢，矩阵越小越明显 | 固定 K、N 扫 M，算算术强度，再对照持续算力和带宽 | 接近带宽线去 **F** [02.8 数据复用](../experiments/02.8-ppu-shared/README.md)。远离上界先查 [02.2 内核选择](../experiments/02.2-ncu/README.md) |
| 前向没问题，反向爆显存 | 记录峰值时刻，分清常驻状态和活跃的激活、梯度 | 激活占主导去 **G** [02.375 重算](../experiments/02.375-ddp-checkpoint-budget/README.md)。状态占主导去 **E** [02.328 分片](../experiments/02.328-adamw-ownership/README.md) |
| 单机正常，跨机加卡收益小 | 先固定全局工作量，再比较同消息量的单机与跨机曲线 | 通信基线异常去 **H** [02.521 网卡路径](../experiments/02.521-h200-nccl-paths/README.md)。基线正常看 [02.346 到达偏差](../experiments/02.346-ddp-straggler/README.md) 和 **D** [02.320 分桶](../experiments/02.320-ddp-buckets/README.md) |
| AllReduce 快了，整步没快 | 同一分桶分别计时独立归约、完整回调和原生训练 | 回调丢掉收益查 [02.470 钩子开销](../experiments/02.470-ddp-hook-controls/README.md)。放回训练才丢失，查 [02.322 计算与通信时间线](../experiments/02.322-overlap-trace/README.md) |
| 训练吞吐上升，验证效果下降 | 核对有效 token 分母、全局批量及固定种子的参数净变化 | 更新已经不同看 **I** [02.327 权重](../experiments/02.327-ddp-weighting/README.md)、[02.326 舍入](../experiments/02.326-ddp-scaling-order/README.md)。短跑一致再看 [02.249 学习率与留出误差](../experiments/02.249-ppu-train-relu-drop-timing/reports/results.md) |

## 你在这里

**当前在 C → D → E 的交界处。** 建议先用三份旧实验把这段连起来，再开始新的性能分析。

1. [02.320 看桶何时能出发](../experiments/02.320-ddp-buckets/README.md)。实测的 64 MiB 梯度在 25 MiB 分桶目标下，重建成 28、28、8 MiB。第一个桶必须等相应层算完，最后一个桶留给反向计算覆盖的时间最少。
2. [02.523 看谁覆盖了谁](../experiments/02.523-overlap-budget/README.md)。独立的 GEMM 与通信实验中，一个窗口里并行执行多耗时 65.75 μs。把计算增加到四次的另一组窗口里，并行反而省下 316.04 μs。这里只说明重叠机会和竞争的关系。
3. [02.526 回到训练步](../experiments/02.526-ddp-compression-cost/README.md)。双机 16 卡、64 MiB 梯度下，与动态分配相比，复用 BF16 缓冲区的独立回调速度比为 **1.494×**，整步只有 **1.000×**。换成原生 DDP 作基线，复用方案整步为 **0.803×**。三者的比较对象不同。

**[02.527 从回调到参数更新](../experiments/02.527-ddp-update-timeline/README.md)** 已用存档事件复算。[02.528 单机 8 卡对照](../experiments/02.528-ddp-single-node/README.md)也出现了回调提前、更新结束更晚的样本。[02.529 Nsight Systems 时间线](../experiments/02.529-ddp-nsys/README.md)拆开了 FP32 路径的更新区间，展示末核完成后等待主机记录结束事件的例子。压缩路径仍待单独采集。先用 [02.322 已有时间线](../experiments/02.322-overlap-trace/README.md) 练习阅读。再在同一训练配置下对齐桶就绪、归约开始、写回结束和优化器开始四个时间点。要回答的是「究竟哪个依赖推迟了更新」。若最后一次写回提前，更新仍没提前，就继续找更晚的依赖或主机提交空档。现有分项计时还不能证明具体原因。

## 走向大模型训练

上述实验以单算子、小网络和 DDP 为主。回到[原文](https://anijain2305.github.io/posts/kimi-k3-roofline/)的整机群训练问题，接下来要把三个预算合在一起。以下右列是后续方向，不代表已有完整课程。

| 要做的决策 | 已有基础 | 下一块要补的证据 |
|---|---|---|
| 一卡能放下多少？ | **G、E** 的激活重算、梯度生命周期、优化器状态分片 | 完整 FSDP / ZeRO 方案的参数展开、预取与峰值显存，卸载后的传输代价 |
| 一个 Transformer 层要多久？ | **B、C、F** 的 GEMM、反向和带宽基线 | Attention 随序列长度变化的成本，MoE 路由、专家负载和 All-to-All |
| 固定训练目标用多少卡、怎样分？ | **D、H** 的数据并行、跨机通信与重叠 | 联合比较数据、张量、流水线和专家并行，估算气泡、通信组和每步时间 |
| 整个任务能否按预算结束？ | **A、I** 的输入供给与达标时间 | 验证、持久化检查点、故障恢复和卡时成本。持久化检查点用于恢复，激活检查点用于重算 |

[按主题展开实验档案](../README.md#实验档案) · [配套练习和答案](../reports/study-20261222.md) · [第一次运行](../README.md#第一次运行)

<details>
<summary>原文小节与早期课程规划 · 03–08 为原定专题号</summary>

| 课次 | 对应原文 | 要回答的问题 | 实验产出 |
|---|---|---|---|
| [01 GEMM](../experiments/01-gemm/README.md) | §1、§4.1 | 固定 K、N 时，M 如何影响吞吐？ | 不同形状的耗时和 TFLOP/s |
| [02 HBM 与 Roofline](../experiments/02-roofline/README.md) | §4.1 | 访存和算力哪个限制了速度？ | 有效带宽、算术强度与上界 |
| [02.1 持续算力](../experiments/02.1-gpu-sustained-performance/README.md) | §4.1 | 功耗和频率如何随持续计算变化？ | 时序图与三轮对照 |
| [02.2 Kernel 分析](../experiments/02.2-ncu/README.md) | §4.1 | 形状如何影响 Kernel 选择和归约？ | 活动追踪、独立计时、驻留上限 |
| [02.3 手写 GEMM](../experiments/02.3-cuda-gemm/README.md) | §4.1 | 每个线程负责多少输出，数据在哪里复用？ | CUDA、WMMA、cuBLAS 对照 |
| [02.4 PPU 建模](../experiments/02.4-ppu-m890p/README.md) | §4.1–4.2 | 如何测得 PPU 算力和通信曲线？ | 单卡模型与多卡预测 |
| [02.5 跨硬件对照](../experiments/02.5-ppu-gemm/README.md) | §4.1–4.2 | 如何对齐形状和测量条件？ | 预热、内核与通信对照 |
| [02.6 PPU 行跨度与复用](../experiments/02.6-ppu-stride/README.md) | §4.1 | 怎样让一个 warp 重复使用输入？ | 填充与分块对照 |
| 03 模型状态 | §2 | FSDP 分片后还要展开多少权重？ | 常驻状态和峰值工作集估算 |
| 04 激活 | §3 | 重计算和卸载分别省多少显存？ | 峰值显存与单步耗时对照 |
| 05 Attention 与 MoE | §4.1 | 序列长度和专家负载怎样改变算子耗时？ | 按实际形状测量的算子表 |
| 06 集合通信 | §4.2 | 消息大小和拓扑怎样影响时延？ | 不同通信组的带宽曲线 |
| 07 计算与通信重叠 | §4.2.2 | 并发时各自变慢多少？ | 独立和并发耗时对照 |
| 08 并行策略 | §4.3–5 | 固定全局 token 数时，哪些配置可行且更快？ | 预测排名、实测排名及误差 |

**跨硬件比较**

先固定矩阵形状、数据类型、计时范围和重复次数。记录设备具体型号、软件版本和拓扑。缺失的精度或算子标为不支持，切换精度后单独列组。保留未用于拟合的形状检验预测误差。

</details>
