# 2026-12-22 夜间实验进度

北京时间 00:25 起，基线 training-perf-lab 1c8cf64，AiInfraKB 119e2d0。两个工作区只提交本轮文件。按阶段本地提交。每次实验使用获分配的空闲节点、唯一输出、新进程组、超时和独占锁，不保存内部日志、地址或账号。9 点在本会话汇报。

## 路线

1. [02.316](../experiments/02.316-multinode/plan.md) 验证 H200 双节点与 PPU 新鲜基线，分离卡数和节点数。
2. 02.317 比较两平台同口径曲线、协议启动开销和大消息斜率，以留出尺寸检验外推。
3. 02.318 以独立进程比较默认、Ring、Tree、可用时的 NVLS，核验实际选路。保留不支持的证据。
4. 02.319 并发与串行对照、02.320 真 DDP Bucket 和 02.321 扩展性。按卡上实验结论继续，更多轮次要有新对照。避免重复空跑。
5. 汇总学习要点、易混单位和题目及独立答案，维护 [晨报](morning-20261222.md)。

## 00:25–00:43 首批实测

| 阶段 | 目标与结果 | 本地提交 |
|---|---|---|
| [02.316](../experiments/02.316-multinode/README.md) | 两平台 20 组，560 个形状组合。排除一组尾部有独立负载的样本后独立补齐。16 卡 AllReduce 256 MiB 为 208.32 和 176.85 GB/s | 127ff72、46409c2 |
| [02.317](../experiments/02.317-collective-model/README.md) | 112 个匹配点。用 4 和 64 MiB 预测 16 MiB 的误差中位数分别为 5.13% 和 15.40% | ae354fe |
| [02.318](../experiments/02.318-nccl-algorithms/README.md) | Worker 80 组，512 MiB 默认约 2.04 ms，Ring 约 2.65 ms。16 MiB 默认异常未排除 | 392cd9c |

AiInfraKB 本地 b17e951，kb-0504 至 0506 私有待审。前序草稿 kb-0502、0503、0205。知识库 lint 与 441 项测试通过。新增 4 项训练重放测试。未推送。

## 下一阶段与运行约束

继续 02.319，在 H200 和 PPU 上测 BF16 GEMM、AllReduce 单独、串行、异步重叠，同时保持输出正确。按慢 rank 对整窗计时，结合独立启动和逆序复测。随后 02.320 用真实 PyTorch DDP 观测桶重建后的实际大小与迭代耗时，02.321 固定每卡与固定全局批量扩展，优先解决异常和预测检验。结合 [学习单](study-20261222.md) 继续写题与参考答案。

复用 02.316 的 scripts/launch.sh，参数为平台 h 或 p、节点数、每节点卡数、A 或 B、新的共享绝对输出路径、未占用端口、可选的绝对 Python 脚本。自定义脚本接收输出路径和轮次两个位置参数。每个 rank 使用 rank-两位编号.jsonl 文件，形成独立 SHA 清单，离线复算可用 02.316 的 verify_state。用新目录，保留 private 在工作端，不能回传地址和内部日志。旧阶段数据只读。每个作业应有超时，空闲检查失败要跳过并择机重测。必要时用单节点 Worker 跑相同协议。

H200 两台节点的定时 BF16 正确性检查只在空闲时运行。新脚本与 02.316 一样在节点上拿 $HOME/.training-perf-lab-nccl.lock 排他锁，先确认没有外部作业，再测量；锁由启动脚本在收尾释放。已确认 00:31 和 00:36 忙时跳过、00:42 空档两台均校验成功。08:42 前结束，PPU 无模拟负载。正式性能数据独立记录。

## 00:45–00:59 · 通信重叠、DDP 与扩展性

|阶段|验收与发现|提交|
|---|---|---|
|[02.319](../experiments/02.319-communication-gemm/README.md)|两平台单机和双机 32 组，有 20 组异步提交稳定快过串行 3%。PPU 双机 4 MiB 与一次矩阵乘反而降速到 0.67×|2b7cce9|
|[02.320](../experiments/02.320-ddp-buckets/README.md)|96 组 DDP。4 MiB 单参数、25 MiB 配置实际是 28+28+8。PPU 16 卡每卡 2048 行的单桶是唯一两轮都过 3% 的候选|23bdc39|
|[02.321](../experiments/02.321-ddp-scaling/README.md)|新数据复验单桶，16 卡目标形状两轮继续获益。PPU 32 卡弱扩展约 3.45×，强扩展约 1.15×|910e0be|
|[02.322](../experiments/02.322-overlap-trace/README.md)|24 个跟踪窗口、192 份 rank 级轨迹。确认交叠和退化可以同时出现。6 个窗口偏差大于 5%|bf1a4b5|

本轮 4 阶段均有原始脱敏数据、脚本、复算与检查。AiInfraKB 085780c（kb-0507～0510 私有待审，复用 0499、0505，lint 和 441 项测试通过）。未推送。主实验均正常结束。健康监测留到 08:42，仅空档运行。

### 后续可优先验证的题目

- 从 02.323 开始，以 02.320 的 16 层真实 DDP 为模型，验证梯度累积时每步同步与前 K−1 步 no_sync 的效果，固定全局有效样本数及学习率并核验末态等价。计时含前后向和 SGD，改变微批次数，比较完整大批基线，切忌把吞吐和减少优化器步数混在一起。
- 接着考察通信 hook 的压缩收益与数值偏差、桶的实际就绪时间、按层反向分布、分片优化器开销和内存、并行方式的选择。优先实测，必要时复验跨节点单端口路径和 16 MiB 抖动。保持同一条学习主线并稳步推进。对课次报告去重，避免在晨报中反复堆表。
- 02.320 采集使用 rank-00.jsonl 格式。之后复用 02.316 启动器必须传脚本的共享绝对路径。各组独立生成校验清单，运行前后校验卡占用，若遇未通过的组用新目录和新端口重测，不能把不完整样本拼进有效结果。

## 01:03–01:17 · 梯度累积、显存与归约数值

两平台原分配各完成 15 个进程组，含 8 / 16 卡。各课次均归档方案、脚本、逐 rank 数据、设备状态、校验清单和分析。实测全部退出，H200 空档健康检查进程存活，最近一次两台各 8 卡校验通过。02.323 的 PPU 双机 A 轮结束时一侧 elastic 退出屏障出现连接关闭日志。启动器正常返回，训练末尾的进程组 barrier、16 个 rank、前后占用和复算门槛均通过，保留并注明该现象。未由此判断网络稳定性。

|阶段|实测结论|提交|
|---|---|---|
|[02.323](../experiments/02.323-ddp-accumulation/README.md)|12 组有 9 组末次同步比每次同步两轮都快 3% 以上。无一能追平完整批。K=4 的额外显存 135 对 71 MiB 成为后续对照目标|65f47b7|
|[02.324](../experiments/02.324-ddp-compression/README.md)|原生、FP32、BF16、FP16 hook 比较。16 个压缩候选只有 PPU 双机每卡 2048 行 FP16 两轮超过 3%|ce5dccf|
|[02.325](../experiments/02.325-ddp-bucket-storage/README.md)|2×2×2 对照，观察七个存储点。只有启用梯度桶视图且最后同步时，原地清零较置空降低绝对峰值 64 MiB|2ee7577|
|[02.326](../experiments/02.326-ddp-scaling-order/README.md)|新种子 PPU FP16 预除吞吐 1.034 和 1.021 倍，未通过复验。后除减小首步梯度误差，未解决稳定提速问题|c271dc7|
|[02.327](../experiments/02.327-ddp-weighting/README.md)|两平台各 16 卡。24 个实测标量梯度与各自解析预测误差 <1e−5。只有按全局有效数加权同时满足四种目标|228e0d0|

训练仓 23 项回归通过。AiInfraKB 19a5da8，关联 0508，新增 0511～0515 私有待审草稿，lint 和 441 项测试通过。各仓只在本地提交。晨报和练习 11～14 已更新。

### 后续实验建议

从 02.328 开始，对比标准 DDP + 常规 AdamW 与按层分配优化器状态后同步参数。先按元素核算 FP32 参数、梯度、两份动量的字节和预期节省，实测状态张量、清梯度前后 active 与绝对峰值，分段及整步计时，同初值比对末态，保留 8 / 16 卡和独立种子对照。再考虑扁平分片、ReduceScatter 和 AllGather 的组合，区分教学实现与生产框架。真实优化先找瓶颈，明确数值门槛，适时补 profiler。后续关注数据加载、完整训练链路与验证。晨报按主题精简，避免重复堆叠。

## 01:21–01:35 · AdamW 分片、基线强度与更新轨迹

H200 和 PPU 原分配各完成 16 个进程组。均使用逐组锁、占用检查和超时，所有正式组已退出。H200 双节点独立检查在 01:19:56 各 8 卡通过，01:30:04 因实验占用跳过，01:34 确认监测进程存活。新增阶段均有方案、代码、校验清单、脱敏采样与可复算 CSV。

|阶段|发现|本地提交|
|---|---|---|
|[02.328](../experiments/02.328-adamw-ownership/README.md)|DDP 按层分状态在 16 卡节约 120 MiB。PPU 广播降速，合并发布吞吐约 1.16 倍|001500f|
|[02.329](../experiments/02.329-flat-optimizer/README.md)|PPU 双机分片方案改用 ReduceScatter 再快 8.4%～8.7%，每卡峰值仍 294.25 MiB，H200 两轮方向反转|5783abd|
|[02.330](../experiments/02.330-adamw-baseline/README.md)|20 组对照只有 PPU 两种规模的逐参数分片同时通过两轮速度及精度门槛。H200 首轮候选未稳定复现。foreach、fused 的偏差超限行保留并显式标记|afae385|
|[02.331](../experiments/02.331-adamw-kernels/README.md)|固定梯度 16 个张量，三种实现每步 128、8、2 个内核；单张量 PPU fused 更慢。测得跟踪扰动，排名只用未跟踪计时|6a4729a|
|[02.332](../experiments/02.332-adamw-drift/README.md)|双机四个检查点复验。41 步同接口分片偏差 <1e−9，切换为 fused 约 0.38%。尚无真实任务收敛判断|e740287|

训练仓 33 项回归通过。AiInfraKB f5e95c9，复用 0513，新增 0516～0520 私有待审，lint 和 441 项测试通过。未推送。学习单更新至第 18 题。

### 下一轮方向

从 02.333 开始，可先做更新轨迹的反事实对照：同一批样本，给逐参数和 fused 两套权重喂完全相同的动态梯度，再和各自前向反向的结果对照，分离更新舍入与反馈；切换 FP32 前向时控制 TF32 和运算路径。随后推进真实数据流水与 DDP，区分每卡 DataLoader 工作进程、锁页内存、双流、CPU 过载、最慢 rank 到达差异。检查跨节点可用 CPU 配额与共享内存，使用小而有界的合成数据，无需下载数据。优先形成可复现因果对照。可复用 02.328 的分段计时及 02.332 的逐检查点诊断。后续晨报压缩为少数决策和学习路径，详细阶段留在本文件。

## 01:39–01:53 · 动态梯度与真实数据供给

两平台原分配各完成 12 个进程组，正式测试均已退出。H200 双机 01:41 与 01:52 两次空档检查各 8 卡全部通过，01:46 因实验占用跳过。01:52:08 后主节点没有计算进程。开测前 H200 两节点可见 CPU 各 162，PPU 各 256，PPU CPU 配额折合 240 核。H200 主节点 cgroup v1 事后读取配额折合 160 核、累计 nr_throttled=0，不能据此排除线程调度竞争。各节点共享内存充足。每课含实验预设、脱敏原始数据、SHA 清单、脚本、复算表与结论。

|阶段|发现|本地提交|
|---|---|---|
|[02.333](../experiments/02.333-adamw-feedback/README.md)|16 卡给 fused 复制每步动态梯度，41 步偏差约 0.00046%。独立反向时 BF16 约 0.38%，FP32 约 0.059%～0.069%|36f54df|
|[02.334](../experiments/02.334-ddp-loader/README.md)|8/16 卡真实 Loader。H200 双机 A 轮每卡 2 worker 比 0 worker 的 next 短很多，整步却 8.98 对 5.78 ms|1ebf214|
|[02.335](../experiments/02.335-ddp-copy-stream/README.md)|PPU 16 卡预打包输入，双流双槽比同流提高约 4.6%，H200 未稳定复现|7731941|
|[02.336](../experiments/02.336-ddp-input-stages/README.md)|H200 16 卡 0→2 worker 的主机训练提交中位数 3101→7921 μs，设备复制间隔仅 171→210 μs。直接写锁页槽相对 pin0 两轮有益，PPU 未复现|8cf607b|
|[02.337](../experiments/02.337-ddp-loader-bypass/README.md)|H200 保留 2 worker 锁页取数但取消 H2D，吞吐仍仅驻留的 41%～42%。上传不足以解释主要差异|a30e233|

训练仓 43 项回归通过。AiInfraKB 5c4a371，复用 0520、0497、0495，新增 0521～0525 私有待审，lint 和 441 项测试通过。只在本地提交。学习单新增 19～22 题。

### 下一轮建议

从 02.338 开始追查 H200 的主机训练提交为何变慢。保留设备输入和 CPU 取数旁路；对照 2 worker + 锁页线程传输标量、不同字节负载、真实行重排或仅读取预打包张量。采集主线程 thread_time_ns 和 perf_counter_ns 的差、上下文切换、cgroup CPU throttling 增量及线程数，避免把阻塞时间直接解释为 GIL。再试真实 DDP 的低提交开销路径与复制方式、慢 rank 干预、预取对突发与持续不足的影响。用 A/B 实测后优化，不修改系统调度、集群配置。继续精简晨报并整理数据表。

## 01:57–02:11 · 后台取数与共享槽复验

两平台各 12 个原分配双机 16 卡进程组全部退出。H200 空档检查 02:02:59 因占用跳过，02:08:34 两节点各 8 卡通过。各课均含计划、脚本、逐 rank 记录、校验清单和复算报告。

|阶段|发现|本地提交|
|---|---|---|
|[02.338](../experiments/02.338-loader-cpu/README.md)|H200 空闲进程未复现退化。固定设备输入，CPU 同为 8 MiB，预打包对新建重排，训练提交墙钟明显变长而线程 CPU 时间相近|77c6c34|
|[02.339](../experiments/02.339-loader-storage/README.md)|恢复实际上传，直接写共享槽，H200 1.958 / 2.007 倍，PPU 没有稳定收益|68931b1|
|[02.340](../experiments/02.340-loader-allocation/README.md)|2×2 对照，H200 复制和重排均复现约两倍，替换操作差异小于 1.2%|7d4ffc5|
|[02.341](../experiments/02.341-loader-validation/README.md)|每卡 120 个变化排列，23,040 个实际上传批逐元素一致，H200 1.879 / 1.944 倍，叠加双流未进一步稳定加速|3e0834e|
|[02.342](../experiments/02.342-loader-sharing/README.md)|H200 逐批 share_memory_ 中位数 6.42 / 6.62 ms，复制到既有槽约 1.53 / 1.51 ms。前者 worker 观测区间次缺页中位 2048，具体系统成本未分离|c079f42|
|[02.343](../experiments/02.343-loader-ticket/README.md)|仅传序号并在主线程锁页更慢。H200 共享槽后台锁页对手写主进程基线 1.467 / 1.299 倍|9af5a94|

新增 [复算图](loader-20261222.svg) 与 [脚本](scripts/loader_20261222.py)，保留同轮分母。训练仓 55 项回归，AiInfraKB 89de733，复用 0525、0495，新增 0526～0531 私有待审，lint 和 441 项测试通过。未推送。学习单更新至第 26 题。

### 下一轮建议

从 02.344 继续。已有可靠的共享输出基线，可加入单个慢 rank，比较 prefetch_factor=1/4 对短暂抖动与持续供给不足的作用。相同输入、固定延迟注入点与剂量，控制每步显式同步和异步排队；同时报告全局吞吐、最慢 rank、其他 rank 的 DDP 等待。保留预热和窗口边界对队列补货的影响，避免只测启动时间。若修改槽池需检查最大在途数，保证 CPU 槽不会提前复写，变化排列逐批对照可参照 02.341。后续可做 bucket 就绪时间、长尾、整链路联合验证。

## 02:15–02:29 · 慢供给如何变成通信等待

两平台均沿用原分配双机 16 卡，每平台 6 项 × 2 轮，独占锁与超时，均完成并回收脱敏数据。空档健康检查进程在运行，遇实验占用会跳过。以下均为新增实测。

|课次|观察与边界|本地提交|
|---|---|---|
|[02.344](../experiments/02.344-ddp-prefetch/README.md)|两名 worker，因子 1→4，持续慢供给下深队列只恢复到对应 clean 的 47–60%，异步突发组 H200 方向不稳|90d1667|
|[02.345](../experiments/02.345-ddp-drain/README.md)|逐步排空后，间歇等待下深预取吞吐 H200 1.154 / 1.221，PPU 1.214 / 1.232 倍|1ec2c48|
|[02.346](../experiments/02.346-ddp-straggler/README.md)|单 rank 迟到 12 ms，DDP 对端多等 11.52–12.02 ms，本地对照变化不到 0.04 ms|c49a9e5|
|[02.347](../experiments/02.347-ddp-bucket-wait/README.md)|H200 三桶回调等待相加超过 36 ms，并集不足 14 ms。PPU 两轮重叠差别大|5de08cd|
|[02.348](../experiments/02.348-ddp-late-layer/README.md)|移动梯度暂停位置显著改变区间和，H200 A 整步仅差约 0.07 ms|a5a3cbc|
|[02.349](../experiments/02.349-ddp-native-trace/README.md)|原生三核按序驻留，128 条脱敏轨迹，7/8 组跟踪扰动超过 5%，仅看结构|cfc7e4b|

[实测桶时间图](buckets-20261222.svg) · [复算脚本](scripts/buckets_20261222.py)。训练仓 67 项回归通过，学习单至第 30 题。AiInfraKB c6d8398，新增 0532～0537 私有草稿和证据，lint 与 441 项测试通过。未推送。

### 下一轮建议

从 02.350 继续。用同种子、同输入、固定 16 槽，在慢 rank 单独增加 worker 数，分离供给速率与在途深度，比较等在途任务数和等 worker 两种对照。按整窗吞吐、逐批内容正确性和其他卡尾延迟判定。另可在无跟踪原生 DDP 扫描不同迟到剂量及桶大小，寻找能被剩余反向掩盖的范围，避免将 profiler 的结构直接当正常耗时。

## 02:33–02:47 · 生产者、周期慢批与延迟预测

H200 和 PPU 两边原分配各双机 16 卡，每平台 6 项 × 2 个完整独立轮次。02.351 首轮两边都因旧基准键失效而在输出前中止，修正后从头重跑，失败轮未计入。所有有效作业均用独占锁、占用检查和超时。H200 空档检查两机通过，02.353 A 等检查完成后于 02:40:47 开始，没有混跑。

|课次|观察与局限|本地提交|
|---|---|---|
|[02.350](../experiments/02.350-ddp-supply/README.md)|相同 8 项在途，慢 rank 从 2 × 4 改 4 × 2，H200 1.838 / 1.707 倍，PPU 2.053 / 2.038 倍。无额外等待未稳定获益|23176e9|
|[02.351](../experiments/02.351-ddp-periodicity/README.md)|每四批 16 ms 迟到，四名 worker 因子 2，轮换位置后 PPU 1.169 / 1.148 倍，H200 无重复收益|dd02fcf|
|[02.352](../experiments/02.352-ddp-delay-sweep/README.md)|PPU 25 MiB 上限下请求等待 1 ms，前向前多约 1.04 ms，末梯度回调多约 0 ms|1635f65|
|[02.353](../experiments/02.353-ddp-stream-fence/README.md)|先排空当前计算流再等，PPU 末梯度 1 ms 基本全暴露，H200 未复现同样机制|9b926cd|
|[02.354](../experiments/02.354-ddp-worker-cycle/README.md)|36 组慢批实际触达人数符合 W/gcd(W,p)。p=W 时 PPU 只有同设置 clean 的 86.2–90.0%|0794571|
|[02.355](../experiments/02.355-ddp-slack-model/README.md)|仅用 4 ms 校准，五点误差每组均低于按零延迟排空时间预测。H200 2048 行跨轮迁移误差 429 μs，需现场校准|9fc6715|

[暴露比例图](exposure-20261222.svg) · [复算](scripts/exposure_20261222.py)。学习单至第 35 题。训练仓 79 项回归通过。AiInfraKB a5daa8b，新建 0538～0543 私有待审事实和证据，关联 0532、0534 等。lint 和 441 测试通过，未推送。

### 下一轮建议

从 02.356 继续。把逐步对齐、无更新时的末端延迟模型迁移至连续 DDP SGD（每窗口才对齐排空），比较启动前与末梯度、每步等待与周期等待。固定样本和更新路径，使用同一配置与同一轮的无等待基线，核对窗口最慢 rank 和累计更新误差，勿用单步增量直接预测整段。可接着比较稀疏长尾和均匀延时、固定与轮转慢 rank，同一等待预算下改变各卡到达时序。

## 02:51 起 · 连续训练、在途步数与工作量偏斜

各平台沿用原分配双机 16 卡。H200 的 02.359 首轮 rendezvous 端口被占用，未干预占用者，超时自动清理本次未成功初始化的任务。独占锁释放后改端口和输出路径，重新完成两轮。纸面规则与实测分开记录。

|课次|主要结果|本地提交|
|---|---|---|
|[02.356](../experiments/02.356-ddp-delay-window/README.md)|连续 SGD 大幅降低 PPU 前向前间歇等待对最慢窗口的影响|b05c71c|
|[02.357](../experiments/02.357-ddp-rank-rotation/README.md)|32 × 8 ms 暂停从固定单卡改轮换，H200 约 2.63 倍，PPU 2.69 / 2.80 倍|b3a7a36|
|[02.358](../experiments/02.358-ddp-inflight/README.md)|PPU 从 1 步放宽到 4 步吞吐提速约 30%，H200 设备步间隔 p95 仍高|6aa1760|
|[02.359](../experiments/02.359-ddp-shock-spacing/README.md)|同样 4 × 8 ms，在开头连续出现与在后面分散出现效果不同。[图](spacing-20261222.svg)和[脚本](scripts/spacing_20261222.py)|21528c3|
|[02.360](../experiments/02.360-ddp-delay-phase/README.md)|相同单卡预算，PPU 一步在途时轮转增量 257 ms，全体同两步约 16 ms|336a416|
|[02.361](../experiments/02.361-ddp-shape-skew/README.md)|真实行数不均衡下 PPU 逐步轮换重卡无法恢复均分吞吐，H200 没有稳定复现同等损失|8991385|
|[02.362](../experiments/02.362-ddp-queue-model/README.md)|队列模型回顾 136 个条件，整窗增量平均绝对误差 H200 9.41 ms、PPU 0.79 ms，未做独立盲测|159004f|

复算 02.361 时先检查 data/h 和 data/p 均含 28A、28B 的 SHA256SUMS，再在本课目录执行 `python3.10 -B scripts/analyze.py`。源代码保留分片和有效分母，比较行数不均时以有效行吞吐为准。

本轮 24 个完整实测任务按平台核对无重叠，另做一次离线分析。训练仓 93 项回归通过，练习至第 40 题。AiInfraKB 96fb5ce，关联 0540 等，新增 0544～0550 私有待审草稿和证据，lint 及 441 项测试通过。未推送。

### 下一轮建议

从 02.363 开始。冻结 02.362 的 h、g 和两步递推式，先生成独立预测，再测新等待剂量（如 3、6、12 ms）、步数和间距，避免在测试集上选参数。可复用 02.357 的 run、02.356 的 replay 和 02.358 事件限制，重采需保留它们和 02.320。重点复验 2 步上限的偏差、H200 主机开销波动，以及把 02.361 的行数不均延伸到梯度累积和有效 token 归一化。避免复用已占用的 30022 端口。

## 03:09 起 · 独立预测与有效行归一化

本轮双平台原分配各双机 16 卡。两次预测分别先提交为 cb4ef8b 和 e160f2f，保存所有验证条件的实测值和反例。各组新采样不含输入准备和真实存储。训练语义压力测试与性能对照分开。

|课次|双轮结论和局限|本地提交|
|---|---|---|
|[02.363](../experiments/02.363-ddp-queue-holdout/README.md)|60 个新条件，整窗误差 H200 10.00、PPU 3.19 ms，PPU 两步在途系统性高估|45c9eb0|
|[02.364](../experiments/02.364-ddp-unequal-accum/README.md)|PPU 互换重卡时末次归约比每次归约快约 29%；H200 无稳定收益|13685f5|
|[02.365](../experiments/02.365-ddp-denominators/README.md)|错误本地均值有时仅偏 1.27%，数值阈值无法保证每行等权|2d3da38|
|[02.366](../experiments/02.366-ddp-overlap-prediction/README.md)|48 个新条件，简化近似改善两步在途预测，H200 三步组退化|c0da13b|
|[02.367](../experiments/02.367-ddp-local-merge/README.md)|计入实时拼接的互换组，H200 1.734 / 1.845 倍，PPU 1.457 / 1.462 倍。未测显存峰值|a2defec|
|[02.368](../experiments/02.368-ddp-data-bias/README.md)|同种子标签偏置使错误分母引起的固定分片更新相对误差从约 3.6% 升至约 602%|7d6239b|
|[02.369](../experiments/02.369-ddp-count-reduce/README.md)|32 步计数一次 SUM 比逐步回读快，依赖提前知道本地元数据|4eaa3c7|
|[02.370](../experiments/02.370-ddp-bias-trajectory/README.md)|偏置组首步梯度余弦为负，原始目标约 0.998。分开验证幅度和角度|10f32e7|

[权重图](weights-20261222.svg)和[复算脚本](scripts/weights_20261222.py)，学习单至第 45 题。

两个平台 32 个完整任务分别核对时间无重叠，H200 两机空档检查正常。训练仓 109 项回归通过。AiInfraKB a9e6db0，新增 0551～0558 私有待审草稿，关联 0549、0550、0515 等，lint 和 441 项测试通过。未推送。

### 下一轮建议

从 02.371 继续。优先补齐 02.367 合并微批的峰值显存、激活和显存约束下的吞吐对照，再把 02.369 拓展至动态未知计数、有效行为空的 rank 和整个更新为空时的正确跳过策略。可比较梯度归约后统一缩放、预先统计与梯度裁剪顺序，核验优化器状态和参数更新。避免只依赖数值阈值，保留同一批次的独立对照。

## 03:27 起 · 两平台各双机 16 卡，空批与激活重算

|课次|本轮结论|本地提交|
|---|---|---|
|[02.371](../experiments/02.371-ddp-merge-memory/README.md)|固定重卡合并额外峰值 618 MiB，交换重卡降至 366 MiB|f99e186|
|[02.372](../experiments/02.372-ddp-empty-update/README.md)|全局空批填零令 AdamW 更新相对差约 14%|67015f0|
|[02.373](../experiments/02.373-ddp-clip-order/README.md)|裁剪前后变换梯度尺度必须同步换算阈值|f6bfbf3|
|[02.374](../experiments/02.374-ddp-clip-training/README.md)|动态计数后缩放 foreach 优于逐张量循环|974c651|
|[02.375](../experiments/02.375-ddp-checkpoint-budget/README.md)|全网每段 4 层重算最省，1.25 倍预算下 H200 选 8 层，PPU 选 1 层|3eed57b|
|[02.376](../experiments/02.376-ddp-checkpoint-placement/README.md)|两微批同预算下，输入端 12 层重算在四组中均最快|3a5e0b7|
|[02.377](../experiments/02.377-ddp-memory-model/README.md)|冻结双峰预测，MAE 从单峰的 19 降到 2 MiB|5804aca / 5878ca7|
|[02.378](../experiments/02.378-ddp-checkpoint-phases/README.md)|独立实测否定输入端重算时前向达峰的解释|c602633|

七项实测，两平台各 14 个完整采集，逐平台时间无交叉。另有一项冻结建模验证。H200 双节点空档检查进程在运行，最近复核每卡均通过。新增[相位图](phases-20261222.svg)和[脚本](scripts/phases_20261222.py)，练习增至第 50 题。训练仓 125 项回归通过。AiInfraKB d7bb9c4 私有草稿 0559～0566，lint 和 441 项测试通过。未推送。

### 下一轮建议

从 02.379 继续。把 02.378 的第二段进一步拆为损失反向、MLP 逐层反传与 SGD。尤其检查固定重卡多出的 56 MiB 是否与两个 FP32 的 7168×1024 临时量有关，设计等价损失实现对照并验证梯度。改变行数与宽度做独立外推，避免把 02.377 的方向误判写成机制。

## 03:45 起 · 损失反向、跨形状验证与重算预算

|课次|结论|本地提交|
|---|---|---|
|[02.379](../experiments/02.379-ddp-backward-peaks/README.md)|损失反向和最后四层重算分别控制两种布局的峰值|69dac0d|
|[02.380](../experiments/02.380-ddp-loss-paths/README.md)|框架 MSE 使损失反向降低 56 MiB，整步仅降 28 或 0|0ce8a8d|
|[02.381](../experiments/02.381-ddp-loss-training/README.md)|移除钩子后峰值差复现，速度增益受布局影响|f918fdb|
|[02.382](../experiments/02.382-ddp-loss-lifetime/README.md)|仅释放预测降低前向 28 MiB，联合残差反向才降低整步 56 MiB|ec46d124|
|[02.383](../experiments/02.383-ddp-loss-window/README.md)|连续 12 步显存改善稳定，H200 时间收益跨过 1|e0786a14|
|[02.384](../experiments/02.384-ddp-peak-prediction/README.md)|冻结预测再测，宽度变化时整体 MAE 从 20.448 降至 2.127 MiB|83b5337 / 0da092b1|
|[02.385](../experiments/02.385-ddp-holdout-rows/README.md)|重卡 5120 行，手写无重算 450 MiB|7dd8cbfd|
|[02.386](../experiments/02.386-ddp-holdout-width/README.md)|宽 1536 时 PPU 无重算比 H200 高 5.5 MiB|ab41d2a4|
|[02.387](../experiments/02.387-ddp-joint-budget/README.md)|同预算前 8 层分两段加残差反向优于前 12 层手写|656efd15|
|[02.388](../experiments/02.388-ppu-weight-allocation/README.md)|PPU 独立探针排除总按整 MiB 计费|b293918d|

H200 16 轮，PPU 18 轮，各平台内时间无交叉。训练仓 145 项测试通过。[图表](loss-20261222.svg)及[复算](scripts/loss_20261222.py)，练习至第 55 题。 H200 空档健康检查仍在运行，最近双节点记录通过。AiInfraKB 2d1d682，新增 0567～0575 私有待审草稿，关联 0565、0566 等，lint 和 441 项回归通过。未推送。

### 下一轮建议

从 02.389 继续。可用保存张量的元数据、统计 requested_bytes 和 allocated_bytes 做宽度 1536 的逐层对照，确认额外 5.5 MiB 来源。另可将 02.387 预算法外推到其他行数，与固定分配比较，在训练图中验证精度、耗时和显存。优先复核两个平台实际占用，H200 健康进程与采集共用独占锁。

## 04:03 起 · 显存分配、动态重算与慢卡

|课次|结论|本地提交|
|---|---|---|
|[02.389](../experiments/02.389-ddp-weight-ledger/README.md)|宽 1536 的 5.5 MiB 差额与保留权重逐次相符|e4272379|
|[02.390](../experiments/02.390-ddp-allocator-history/README.md)|预分配释放等大块未消除额外分配|b25df7c5|
|[02.391](../experiments/02.391-ddp-allocator-width/README.md)|宽 1280 仅修正权重仍差最多约 31 MiB|451b0529|
|[02.392](../experiments/02.392-ddp-prefix-budget/README.md)|冻结行数规则后 20 组最短可行前缀全部匹配|765e0c18 / ce72b826|
|[02.393](../experiments/02.393-ddp-dynamic-prefix/README.md)|动态前缀相对固定 12 层，H200 1.16～1.33 倍，PPU 1.07 倍|c1ad6366|
|[02.394](../experiments/02.394-ddp-heavy-ranks/README.md)|单对倾斜时少算 89% 重算工作量，PPU 步时却几乎不变|b8a82bf6|
|[02.395](../experiments/02.395-ddp-activation-ledger/README.md)|6144 行修正权重、ReLU 和残差输出后 1280/1280 次误差小于 0.01 MiB|81695fa5|
|[02.396](../experiments/02.396-ddp-activation-holdout/README.md)|6400 行未解释量最大约 3 MiB|6d330d88|
|[02.397](../experiments/02.397-ddp-rank-phases/README.md)|延后归约揭示轻卡节省转入等待|83dd3b23|
|[02.398](../experiments/02.398-ppu-residual-allocation/README.md)|仅 PPU 新种子，四倍残差分配差修正后 640/640 命中|43691915|

H200 18 轮，PPU 20 轮，各平台内无重叠。H200 空档检查进程在运行，最近两机记录正常。训练仓 165 项回归通过。AiInfraKB 42ab838，新增 0576～0584 私有待审草稿，lint 和 441 项测试通过。练习至第 60 题。未推送。

### 下一轮建议

从 02.399 继续。先在 H200 独立复测 02.398 的残差计数假设，随后进入真实跨卡负载均衡。可从 02.394 的单对倾斜、单节点和分散布局出发，用按行异步重分发与本地重算作对照。把分发、等待、内存和吞吐都计入，验证样本顺序与更新，测量何时值得先平衡。保持原任务身份、锁与每轮清场检查。

## 04:21–04:37 · 从显存分配复验推进到跨机重分发

双机 16 卡，各平台独立核验原任务、排他执行。先做静态偏斜，再固定两种相位测动态序列。记录原始卡级数据，比较整窗最慢卡耗时、实际峰值和样本更新。预设见 46105cb0、fc422b01 和 4f4a6911，4352 行实测超限的注记见 bde8213f。

|实验|本轮结果|提交|
|---|---|---|
|[02.399](../experiments/02.399-ddp-residual-replay/README.md)|两平台各 640/640 个峰值误差低于 0.01 MiB|3527bad6|
|[02.400](../experiments/02.400-ddp-row-redistribution/README.md)|机内异步发送与均分端到端对照|b706b3f6|
|[02.401](../experiments/02.401-ddp-cross-redistribution/README.md)|八对跨机同时发送共 144 MiB，直接搬运比按预算本地重算快|7828552b|
|[02.402](../experiments/02.402-ddp-imbalance-sweep/README.md)|机内首个可复现加速点 H200 4608 行、PPU 4480 行|607709c7|
|[02.403](../experiments/02.403-ddp-cross-sweep/README.md)|跨机两平台首个通过的离散点为 4480 行，4352 行 H200 本地已超预算|89cff909|
|[02.404](../experiments/02.404-ddp-direction/README.md)|144 MiB 改成双向各 72 MiB 未见稳定明显加速|3f57a04d|
|[02.405](../experiments/02.405-ddp-unbounded-baseline/README.md)|允许 562 MiB 后 H200 均分加速变为 0.965/0.976×|2deb0caf|
|[02.406](../experiments/02.406-ddp-partial-balance/README.md)|7168 行部分均分到 5376 仍需重算，较完全均分慢|dfeba580|
|[02.407](../experiments/02.407-ddp-dynamic-redistribution/README.md)|4480 行起搬的错峰策略 PPU 约 1.44×，H200 超预算|88820279|
|[02.408](../experiments/02.408-ddp-dynamic-predict/README.md)|静态最大值预测错峰 MAPE 在 PPU 为 1.99%，H200 为 13.58%|d6587564|
|[02.409](../experiments/02.409-ppu-row-metadata/README.md)|PPU 提前整窗收集行数比逐步收集快 2.2%–2.8%|afc1ea00|

H200 18 轮、PPU 20 轮，平台各自区间无重叠。训练仓回归 167+20 项通过，[扫描图](redistribution-20261222.svg) 的 64 个点及逐字复算通过。AiInfraKB 3dc5d5c，0585–0595 私有草稿，lint 和 441 项测试通过。H200 空档检查进程在运行，04:37 查看时最近两机健康日志为 04:18 成功，期间已完成双机实测。练习至 65 题。未推送。

### 下一轮建议

02.410 在 H200 补齐 02.409 同口径，同时新种子复测 PPU。进一步把实际分配余量纳入按卡选择，用独立新序列检验速度和预算能否同时达标。分开预知计数、逐步同步和跨步预取，后者要把缓冲区增量计入预算。

## 04:39–04:54 · 输入流水线、显存余量与 DataLoader

|实验|主要结果|本地提交|
|---|---|---|
|[02.410](../experiments/02.410-ddp-metadata-replay/README.md)|窗口计数独立复测，H200 仍超预算|304d37e8|
|[02.411](../experiments/02.411-ddp-guarded-schedule/README.md)|保守决策将两平台活跃峰值压至约 343.5 MiB|567c10be|
|[02.412](../experiments/02.412-ddp-metadata-stalls/README.md)|主机等待与训练重叠，PPU 约 2.7 ms 等待对应约 0.13 ms 步时差|dffe7311|
|[02.413](../experiments/02.413-ddp-input-pipeline/README.md)|显存常驻输入双槽用额外 24 MiB，PPU heavy 比单槽快约 2.8%|653acdb2|
|[02.414](../experiments/02.414-ddp-prefetch-events/README.md)|独立 CUDA 事件定位，等待下降和整步加速出现分歧|cf139d45|
|[02.415](../experiments/02.415-ddp-pinned-redistribution/README.md)|加 H2D 后双槽含暂存达 376 MiB|77bdb1d4|
|[02.416](../experiments/02.416-ddp-output-reuse/README.md)|借用输出槽降至 358 MiB，PPU 约 1.15×|0cdaf440|
|[02.417](../experiments/02.417-ddp-online-counts/README.md)|动态错峰中逐步收集计数削弱双槽收益|f5c64af8|
|[02.418](../experiments/02.418-ddp-loader-transfer/README.md)|DataLoader 同步锁页在两平台方向相反|40906ae8|
|[02.419](../experiments/02.419-ppu-loader-thread/README.md)|PPU 后台单线程提前一批，重负载获益、错峰退化|88a8e5f2|

H200 18 轮，PPU 20 轮，逐平台时间区间无重叠，原分配和空闲检查通过。02.419 首次导入失败，未产生测量数据，修复后独立重跑并补回归测试。04:53 H200 空档检查进程运行，04:39 两机健康检查通过，04:49 忙时跳过，之后已完成 02.418。训练仓 208 项回归通过。AiInfraKB 04254a0，私有待审草稿 0596–0605，lint 和 441 项测试通过。练习至 71 题。两仓均未推送。

### 下一轮建议

从 02.420 开始补 H200 后台锁页和 PPU 独立复测。对比每窗口重建线程与长期复用，拆分主机取样、锁页复制、H2D 提交和窗口尾部等待。用有限容量的锁页池对照按需分配，复用前等传输完成，验证样本正确性与实际锁页占用。

## 04:57–05:12 · 生产线程、主机槽和真实传输在途量

|实验|主要结果|本地提交|
|---|---|---|
|[02.420](../experiments/02.420-ddp-loader-thread-replay/README.md)|后台预取的 PPU 固定重卡收益未跨种子稳定复现|9f86d949|
|[02.421](../experiments/02.421-ddp-pin-lifetime/README.md)|跨窗复用线程本身收益不稳|431d83ea|
|[02.422](../experiments/02.422-ddp-pinned-ring/README.md)|固定双槽接近三个或四个槽，单槽受复用限制|b168e84d|
|[02.423](../experiments/02.423-ddp-host-memory-peaks/README.md)|固定双槽移到后台，H200 加速约 1.34 倍|6b82eb53|
|[02.424](../experiments/02.424-ddp-staging-sides/README.md)|一张重卡实时准备就可放慢整步|37ade058|
|[02.425](../experiments/02.425-ddp-shuffled-packing/README.md)|直接写锁页槽避免随机采样中转，四组各赢七块|1f8dbc12|
|[02.426](../experiments/02.426-ddp-balance-host-work/README.md)|交换重轻角色并交错方向，H200 加速 1.256/1.395 倍|1306ad93|
|[02.427](../experiments/02.427-ddp-pin-credit/README.md)|设备事件限制两批主机源，双平台增量最大值均降到 96 MiB|555af84c|
|[02.428](../experiments/02.428-ppu-credit-horizon/README.md)|仅 PPU 复测 36 步，峰值仍为 96 MiB|98cfea07|

原分配双机 H200 16 轮、PPU 18 轮，逐平台时间区间无重叠。02.426 PPU 首次计数函数绑定缺失，首条记录前失败，修复后独立重跑，复算默认参数一并修正。H200 健康检查进程仍在，04:55 最近双机成功，05:10 忙时让出锁。训练仓 226 项测试通过，[24 点曲线](staging-20261222.svg) 与原始数据逐字复算一致。AiInfraKB 566c23d，0606–0614 私有待审草稿，lint 和 441 项测试通过。练习至 76 题。两仓均未推送。

### 下一轮建议

02.429 双平台独立复测 02.428 长窗，注意 H200 没有 02.428 的远端依赖。进一步在不同卡对布局和错峰行数中联合验证动态锁页额度、直接写入固定槽与方向轮换。分开对照预锁页源和真实按步主机复制。报告吞吐、主机活跃峰值、设备增量、最慢线程和更新差。

## 05:15–05:30 · 变长调度与主机锁页峰值

|实验|主要结果|本地提交|
|---|---|---|
|[02.429](../experiments/02.429-ddp-credit-replay/README.md)|双平台 36 步限两批均复现 96 MiB 观察峰值|0c69fbea|
|[02.430](../experiments/02.430-ddp-host-policy/README.md)|重轻轮换让两批上限增量从 96 降至 54 MiB|150191b6|
|[02.431](../experiments/02.431-ddp-skew-order/README.md)|大小错峰时贪心降低均值但峰值上升|010f82e3|
|[02.432](../experiments/02.432-ddp-host-bursts/README.md)|保持平均量，缩短连续重批改善双槽训练|fdbb798f|
|[02.433](../experiments/02.433-ddp-shuffle-balance/README.md)|随机直接装配结合换向，四组均赢七块|5d8eb0ff|
|[02.434](../experiments/02.434-ddp-host-credit-model/README.md)|单批校准后的相邻求和仍未正确预测 1344 个窗口|6c0e0d4c|
|[02.435](../experiments/02.435-ddp-pair-planning/README.md)|两项目标在本序列选出相同的分工|32e05c30|
|[02.436](../experiments/02.436-ddp-host-allocation-trace/README.md)|等待设备事件不等于读取到活跃量立刻降低|a5c3d1db|
|[02.437](../experiments/02.437-ddp-size-class-model/README.md)|基于 PPU 434 开发，按分配规格分别预测，冻结于 ffd746e3|2044d1f3|
|[02.438](../experiments/02.438-ppu-credit-validation/README.md)|PPU 新行数测五种额度，大额度高估|396479b7|
|[02.439](../experiments/02.439-ppu-credit-lookahead/README.md)|PPU 限六批加深队列，预测改善但速度未提升|6d0a1693|

H200 16 轮、PPU 20 轮，逐平台无交叠。02.437 为离线预测。H200 检查进程仍在，05:15 两机健康，05:25 忙时跳过，之后已完成 02.436。训练仓 248 项测试通过。AiInfraKB e4d2b64，0615–0625 私有待审草稿，lint 和 441 项测试通过。练习至 81 题。两仓均未推送。

### 下一轮建议

02.440 用 H200 补齐 02.438 并在 PPU 做独立复验，注意 H200 远端没有 02.438 和 02.439。复核六批额度与不同队列深度的差别，再考虑显式工作集复用及锁页预算下的择优。控制代码重复，最后保留独立留出组。

## 05:33–05:49 · 锁页布局、分配边界与周期切分

|实验|主要结果|本地提交|
|---|---|---|
|[02.440](../experiments/02.440-ddp-credit-validation/README.md)|两批上限预测命中 441 和 448，六批下降到 10 和 96|29f15131|
|[02.441](../experiments/02.441-ddp-lookahead/README.md)|前瞻增至五批 H200 胜 20/28，PPU 胜 7/28|482f78c4|
|[02.442](../experiments/02.442-ddp-host-ends/README.md)|7168 和 1024 行交替，分开双端实际仅增 48 MiB|2cb868f1、bb029c4f|
|[02.443](../experiments/02.443-ddp-variable-ends/README.md)|变长时奇偶独立槽占优，起点残留影响增量口径|e92e89e4|
|[02.444](../experiments/02.444-ddp-reorder-ends/README.md)|同奇偶交换让单数组从 128 降到 64 MiB|159fdf8a|
|[02.445](../experiments/02.445-ddp-one-row-cliff/README.md)|加一行让 64 MiB 档跳到 128 MiB，奇偶独立槽仍 72 MiB|d5f1f693|
|[02.446](../experiments/02.446-ddp-cycle-plan/README.md)|离线求解 192 个周期，奇偶两极分离时 64 组均超限|b16f0a9d|
|[02.447](../experiments/02.447-ddp-cycle-check/README.md)|实机核对预选反例，原顺序、排序和优化的单数组增量分别为 128、128、64 MiB|f7d4b8a5|

双平台各 14 轮，逐平台无交叠。05:31 H200 两节点健康检查通过，05:46 正在训练，检查自动跳过。对 02.442–445、447 各自的原始记录复核，起点高于公共参考的窗口全是每个进程的首个计时窗口。所有块都纳入训练耗时，另列起点正常组与全部组的最高活跃量。训练测试 264 项通过。配套练习至 86 题。

### 下一轮建议

02.448 先隔离首窗残留的来源。可调整验证阶段最后一个布局、在开测前加一次有记录的小锁页申请并释放，检验是否会改变首窗起点。继续比较冷启动与跨窗口持久复用，独立复验一个未按预算筛选的随机周期。明确分开额外活跃量、公共参考、缓存分配量与进程常驻内存。

## 05:51–06:06 · 锁页生命周期和 CPU 放置

|实验|主要结果|本地提交|
|---|---|---|
|[02.448](../experiments/02.448-pin-release-probe/README.md)|同步和释放引用后活跃量可能仍未下降，锁页探针改变计数|608bb461|
|[02.449](../experiments/02.449-ddp-window-probe/README.md)|无筛选周期首窗 64 个进程观察均从额外 64 MiB 降到零|f5bf4f06|
|[02.450](../experiments/02.450-pin-cold-reuse/README.md)|128 MiB 新规格首次申请与再次申请相差多个数量级|a0a24fd0|
|[02.451](../experiments/02.451-ddp-persistent-pool/README.md)|热态保留 48 MiB 池在 H200 只胜 8/28 块|561b400f|
|[02.452](../experiments/02.452-host-affinity/README.md)|64 MiB 主机复制与 H2D 三因素对照|653ac1e7|
|[02.453](../experiments/02.453-small-host-affinity/README.md)|8 MiB 仍观察到 PPU 线程组差异|af168e71|
|[02.454](../experiments/02.454-ddp-copy-affinity/README.md)|固定池，PPU 复制线程换到另一组在 28 块中全部变慢|c35155fd|
|[02.455](../experiments/02.455-ddp-source-affinity/README.md)|改变普通源初始化组后，另一组线程赢 12/28 块|d09ee5cf|
|[02.456](../experiments/02.456-affinity-core-holdout/README.md)|换核心继续复验，PPU 70/72 对变慢|72ad4970|
|[02.457](../experiments/02.457-host-effect-model/README.md)|直接加上主机时间差对四组训练的预测均劣于恒定值|848d5984|

各平台 18 轮真机测量，同一平台无重叠。02.457 仅离线复算。H200 在 05:52 双机核验通过，06:02 实验中跳过检查。训练回归共 284 项通过。练习至 91 题。

### 下一轮建议

02.458 开始把同一训练步的生产线程开始和结束、消费者等待、传输流就绪和反传完成记录到时间轴。先测插桩开销，再检验 02.455 观测的线程组影响有多少位于关键路径。避免用不同进程的最大值直接相减。不要把普通源初始化组视为物理页归属。

## 06:09–06:25 · 下一批请求时机与逐步时间轴

|实验|阶段发现|本地提交|
|---|---|---|
|[02.458](../experiments/02.458-ddp-step-ledger/README.md)|逐步事件影响 H200 速度比 0.945–1.022，PPU 0.970–1.020|d1b59aa6|
|[02.459](../experiments/02.459-ddp-issue-order/README.md)|更新后请求在 PPU 仅胜 1/28 块|b52e85c7|
|[02.460](../experiments/02.460-ddp-issue-trace/README.md)|等待在不同提交顺序下移动至不同设备区段|16fdafe0|
|[02.461](../experiments/02.461-ddp-first-issue/README.md)|仅把首次提前，PPU 后续退化仍在|a84f1288|
|[02.462](../experiments/02.462-ddp-refill-order/README.md)|固定晚取数，提前排队在 H200 胜 23/28，PPU 胜 12/28|2d7cf069|
|[02.463](../experiments/02.463-ddp-long-issue/README.md)|延长到 36 步，H200 早取预排胜 18/20，PPU 胜 8/20|602b8934|
|[02.464](../experiments/02.464-ddp-long-timeline/README.md)|后 24 步同一进程分解，PPU 晚取代价持续至尾段|b517776a|
|[02.465](../experiments/02.465-ddp-short-issue/README.md)|四步短窗，晚取并预排对早取，H200 胜 32/44、PPU 胜 11/44|70add830|
|[02.466](../experiments/02.466-ddp-horizon-model/README.md)|保留首步代价，PPU 四步外推误差从 15.81% 降至 3.37%|bf7d4416|
|[02.467](../experiments/02.467-ddp-rank-attribution/README.md)|把各阶段最慢进程相加在 H200 中位高估 41.85%–48.06%|b3fd0c2d|

各平台 16 轮实测，逐平台无交叠。02.466 和 02.467 为离线复算。训练测试 304 项通过。练习至 96 题。

### 下一轮建议

从 02.468 开始，将双槽请求时机与 DDP 分桶结合。先比较调整 bucket_cap_mb 后反向时间区段和步时，再用带通信钩子的对照核验桶就绪到完成的时间。保留默认归约、不插桩对照、真实重建桶尺寸和更新一致性。不要把异步回调完成的主机时间当作精确设备通信结束。

## 06:27–06:41 · 双槽供数与梯度分桶

|实验|结论|本地提交|
|---|---|---|
|[02.468](../experiments/02.468-ddp-bucket-pipeline/README.md)|常驻锁页改成双槽供数后 H200 单桶收益缩小|06082cb3|
|[02.469](../experiments/02.469-ddp-bucket-events/README.md)|早取预排 H200 B 组反向增加但端到端缩短|03f9a47b|
|[02.470](../experiments/02.470-ddp-hook-controls/README.md)|4 MiB 碎桶逐桶回调打点让 H200 增时 28%–37%|3e9d2930|
|[02.471](../experiments/02.471-ddp-bucket-timeline/README.md)|打点路径下 PPU 单桶对目标 25 胜 41/42|62c0e431|
|[02.472](../experiments/02.472-ddp-two-bucket-control/README.md)|PPU 48+16 对均分、60+4 均胜 42/42|44e51497|
|[02.473](../experiments/02.473-ddp-two-bucket-timeline/README.md)|PPU 早取预排 60+4 首桶回调落后末桶就绪 2464/2464|b5bdcac3|
|[02.474](../experiments/02.474-ddp-bucket-holdout/README.md)|36 步原生 PPU 单桶对 25 胜 29/30，对 60 胜 7/30|7929c034|
|[02.475](../experiments/02.475-ddp-tail-accounting/README.md)|同进程时间守恒，PPU 末桶等待增加但反向仍省 151 μs|dbbe8af4|
|[02.476](../experiments/02.476-ddp-hook-calibration/README.md)|异种子校正后 H200 平均绝对误差反升到 7.69 个百分点|0e95b812|

02.468–474 原分配两平台各 14 轮，逐平台时间区间无交叠。02.475–476 离线分析。训练回归 322 项通过，图表与链接复核，练习至 101 题。

### 下一轮建议

优先补 02.477 直接同轮验证 48+16 相对单桶及 44、52 MiB 邻点。用 02.468 的默认归约脚本扩展，保留 25 MiB 基准、两平台一致的供数、准确性与独占检查。02.474 在 02.472 数据出来之前已固定长窗候选，未测 48。若 48 仍占优，进一步改变每卡行数或跨节点转发，检查结论是否随计算通信比迁移。重点解释 PPU 首桶回调事件与第二桶就绪的先后，避免把回调积压当作链路占用。

## 06:45–07:00 · 分桶复验与微批顺序

|实验|结论|本地提交|
|---|---|---|
|[02.477](../experiments/02.477-ddp-neighbor-holdout/README.md)|PPU 48 对 64 长窗胜 30/30，对 52 只胜 5/30|0928b7d9|
|[02.478](../experiments/02.478-ddp-bucket-rows/README.md)|驻留输入 PPU 每卡 4096 和 8192 行四试次的最低中位数都是 52|99f0bce2|
|[02.479](../experiments/02.479-ddp-row-timeline/README.md)|PPU 48+16 首桶积压从 1024 行约 92% 降到 4096 行 0%|82b4167c|
|[02.480](../experiments/02.480-ddp-microbatch-order/README.md)|保持样本分割只交换先后，大段最后未稳定获益|b0727230|
|[02.481](../experiments/02.481-ddp-last-backward/README.md)|末段不再积压时整步仍可能没有提速|8dab7407|
|[02.482](../experiments/02.482-ddp-sync-order/README.md)|每两段仅末段归约 PPU 胜 168/168、H200 胜 120/168|511ab36a|
|[02.483](../experiments/02.483-ddp-three-microbatches/README.md)|三种微批六个顺序，48 对 64 在 PPU 胜 84/84|cc769428|
|[02.484](../experiments/02.484-ddp-bucket-selection/README.md)|钩子反向最短的布局在 H200 原生数据命中 0/8|3403d9e1|
|[02.485](../experiments/02.485-ddp-order-transfer/README.md)|PPU 延迟归约节省量在 84/84 块都超过顺序差的绝对值|e7f6c3ee|

02.477–483 各平台完成 14 轮，逐平台时间窗无交叠。02.484–485 为离线。02.481 两个平台首次尝试因端口占用未组网，排除后换端口重采。02.486 为启动器回归，提交 f411461b，在 02.316 增加派发前检查，仅本地验证，旧采样沿用原启动器。训练回归 343 项，练习至 106。

### 下一轮建议

从 02.487 继续。若同步启动器，在两个原分配的实验目录同时放入 02.316 的 launch.sh 和 check_port.py，旧脚本不依赖新文件。建议把当前 02.480 的不等长微批和 02.468 的真实供数合并，先保持同一每卡 4096 行全批到达时间，分离拆批对步时、峰值显存和净更新误差的影响，再尝试拆分传输或演算重叠。要区分输入已驻留与传输中的结论。

## 07:03–07:19 · 供数流水线、梯度视图和切分预算

|实验|结论|本地提交|
|---|---|---|
|[02.487](../experiments/02.487-ddp-staged-microbatches/README.md)|同样两段样本调换顺序，额外峰值相差 64 MiB|7bdf7200|
|[02.488](../experiments/02.488-ddp-gradient-storage/README.md)|从空梯度起步的首次峰值遮蔽了视图复用差异|04928539|
|[02.489](../experiments/02.489-ddp-grad-lifetime/README.md)|逐层核对梯度去重存储数，发现分配基准漂移|db853f42|
|[02.490](../experiments/02.490-ddp-preserved-views/README.md)|持续保留视图使均分末段同步的额外峰值从 282 减至 218 MiB|40728cf6|
|[02.491](../experiments/02.491-ddp-split-sweep/README.md)|双槽供数七档切分中，置空梯度以首段 2560 行最省|f9889aa7|
|[02.492](../experiments/02.492-ddp-split-holdout/README.md)|独立八档复核中 2528 行更省，2432 在 PPU 速度更好|6ed07bf1|
|[02.493](../experiments/02.493-ddp-grad-isolation/README.md)|暂停 Python 自动循环回收后负增量仍存在|cf6862f9|
|[02.494](../experiments/02.494-ddp-multisplit/README.md)|保持视图，均分两段改四段省 70 MiB，PPU 吞吐降至约 65%|04205f9c|
|[02.495](../experiments/02.495-ddp-peak-model/README.md)|加入后段梯度项后，峰值预测仍低估最多约 18 MiB|060b1482|

两平台各 16 次完整实测，独占窗口未重叠。02.495 为离线。训练回归 361 项，练习至 111。02.486 启动器与端口检查脚本已在两平台同步。

### 下一轮建议

从 02.496 开始，先尝试单进程组只创建一个模型，用同一模型比较 02.489 和 02.493 的 q48N、q48Z，分开记录每步开始的绝对分配、活跃块和梯度别名。若仍漂移，进一步区分异步释放与同步滞后。再核查 02.492 非整齐行数的临时空间和分配取整，不把工作区猜测写成结论。

## 07:21–07:36 · 逐项核对请求、分配与训练容量

|实验|结论|本地提交|
|---|---|---|
|[02.496](../experiments/02.496-ddp-one-model/README.md)|单实例均分空启动首步 234 MiB，保留视图后两步 170|ca31c406|
|[02.497](../experiments/02.497-ddp-peak-requests/README.md)|13 档切分请求量误差小于 0.002 MiB|05c844d1|
|[02.498](../experiments/02.498-ddp-no-view-control/README.md)|关闭桶视图后 H 原地清零绝对峰值反高 3 MiB|100f31a0|
|[02.499](../experiments/02.499-ddp-cache-control/README.md)|清缓存后 P 置空策略仍比公式多约 18 MiB|add6e6e1|
|[02.500](../experiments/02.500-ddp-allocation-ledger/README.md)|逐项还原 19968 次前向，单次误差均小于 0.0025 MiB|e1d8b3fd|
|[02.501](../experiments/02.501-ddp-request-transfer/README.md)|双槽早取实测六档中置空梯度首段 2528 最省|20276a7e|
|[02.502](../experiments/02.502-ddp-request-sources/README.md)|常驻锁页与晚取复验同一最低点，PPU 2432 最快|dc4617d8|
|[02.503](../experiments/02.503-ddp-peak-transfer-audit/README.md)|匹配形状后 H / P 平均绝对误差降至 1.14 / 1.16 MiB|ce0436b4|

两平台各完成 14 个双机 16 卡任务，独占窗口未重叠，02.503 仅离线。训练测试 377 项，练习至 115。

### 下一轮建议

从 02.504 开始，冻结 02.503 的 kept 估计。沿用 02.501 的 run 函数，只保留 b25 和少数候选，独立种子加反向顺序，检验减少共存实例的影响。另选 02.497 有而 02.501 未测的切分点做双槽验证。再转向固定增量预算下的速度选择，分开比较窗口中位数、最坏块、首步和绝对容量。

## 07:39 起 · 独立预算验证与首步额外同步

|实验|结论|本地提交|
|---|---|---|
|[02.504](../experiments/02.504-ddp-reduced-set/README.md)|七实例中 2528N 在 H 超预算、在 P 通过|314578fa|
|[02.505](../experiments/02.505-ddp-full-control/README.md)|同种子增加至十三实例，H 的 2528N 通过增量预算，绝对分配反升|e9ccf8b9|
|[02.506](../experiments/02.506-ddp-unseen-cuts/README.md)|PPU 的 1536N 单模型校准低估 9 MiB|efd1389d|
|[02.507](../experiments/02.507-ddp-shared-model/README.md)|两模型共用候选，均分保留视图时额外峰值为 218 MiB|1c9bf8c9|
|[02.508](../experiments/02.508-ddp-empty-window/README.md)|从空梯度起步，均分原地清零的整窗峰值增量仍是 282 MiB|e5b24f06|
|[02.509](../experiments/02.509-ddp-first-sync/README.md)|只在首次多同步一段，均分峰值增量降至 218 MiB|aa2c4a84|
|[02.510](../experiments/02.510-ddp-first-sync-trace/README.md)|两步梯度存储轨迹支持视图复用，日志迭代差值不能作精确计数|13087281|
|[02.511](../experiments/02.511-ddp-sync-audit/README.md)|260 MiB 额外预算下首段 2432 行配首步额外同步，在 PPU 两种子各约 6.39 ms|67b16c7b|

两平台各 14 次双节点任务，独占窗口未重叠。02.511 为离线复算。训练回归三批分别通过 167、202、26 项（共 395 项，末批含 02.225 的两个历史用例），练习至 120。

### 下一轮建议

从 02.512 开始。02.510 发现 DDP iteration 记录不能给出每窗同步次数。建议基于 02.509 的 factory 参数，给共享实例注册一次显式计数通信钩子，委托默认均值 AllReduce；按每次调用的桶索引和元素数校验每步的归约，分别比较 12、13、24 次同步反向是否真对应 24、26、48 个桶。仅把插桩用于计数，对照无钩子更新，勿将带钩子的时间混入速度结论。另用无探针 48 步独立种子复验首步额外同步能否摊薄。验证后把约 300 行的晨报加一个短导读，给出推荐先学的 3–5 个实验与练习索引，保留完整报告。08:15 后只收尾。

## 07:57 起 · 核实桶次数，扩展到多微批

|实验|结论|本地提交|
|---|---|---|
|[02.512](../experiments/02.512-ddp-reduction-count/README.md)|12 步归约次数逐桶核实为 24、26、48|26a16d6d|
|[02.513](../experiments/02.513-ddp-short-control/README.md)|两种子复验，均分 PPU 对每段同步快 4.7%–5.4%|c66782b7|
|[02.514](../experiments/02.514-ddp-long-control/README.md)|延长到 48 步，均分峰值仍少 64 MiB|8d44466e|
|[02.515](../experiments/02.515-ddp-selective-sync/README.md)|只给第一个微批增加一次归约，4、8 段都少 64 MiB|81b599c1|
|[02.516](../experiments/02.516-ddp-selective-count/README.md)|S 的 12 步桶回调数固定为 26 次|73c4da93|
|[02.517](../experiments/02.517-ddp-split-budget/README.md)|140 MiB 增量预算下，5 段比 8 段吞吐高约 43% 和 52%|86d2165a|
|[02.518](../experiments/02.518-ddp-amortization/README.md)|G−Z 配对时差全部 16 组都跨零，无法隔离一次同步的耗时|4ba8ee14|
|[02.519](../experiments/02.519-ddp-update-audit/README.md)|按种子检查净更新偏差，PPU 八段 E 最大约 42 ppm|214ee962|

每平台 12 个双节点实测任务，02.518、02.519 仅离线复核。三批训练回归 167、202、42 项。晨报导读 0b2430a9，题目至 125。自动审批拒绝了 02.513 H 端使用通配符取回结果的请求，涉及私有日志范围。改为逐个列出两轮共 52 个普通文件、禁止符号链接和递归，并在源端检查敏感信息。该轮和后续数据已完整校验，无需人工补取。

08:15 后仅收尾核验已有记录，不再启动新实验。保留 09:00 汇报。
