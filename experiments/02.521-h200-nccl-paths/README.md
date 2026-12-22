# 02.521 · H200 单机与跨机 NCCL 对照

[预设问题与口径](plan.md) · [拓扑](reports/topology.csv) · [两轮数据](reports/large.csv) · [逐组 P90 与最大耗时](reports/windows.csv) · [端口收发增量](reports/ports.csv)

2026-12-22，用户标注 H200，两端显示 L20X、CC 9.0、132 SM，驱动 550.127.08，PyTorch 2.14.1+cu130，NCCL 2.30.7。每节点 8 卡，28 个 GPU 对均为 NV18，每卡各有一个 PIX 近邻 mlx5，8 个活动 Ethernet RDMA 端口各报 200 Gb/s。两端独立采集角色，调度表与主机名核对；本地 rank 绑定同号 CUDA 设备。

## 基线

BF16，256 MiB，单位为每卡有效 GB/s。先按窗口取所有 rank 的最大耗时，15 窗取中位，再取独立正反两轮时间的中位后换算。AllGather 计完整输出，其余计完整输入。以下结果不含诊断组。

| 节点数 × 每节点卡数 | AllReduce | AllGather | ReduceScatter | AllToAll |
|---|---:|---:|---:|---:|
| 1×8 | 251.97 | 369.25 | 370.93 | 352.35 |
| 2×1 | 30.50 | 46.83 | 49.83 | 42.99 |
| 2×4 | 170.91 | 176.21 | 184.74 | 73.64 |
| 2×8 | 210.90 | 283.58 | 259.83 | 71.65 |

- 同样是 8 卡，1×8 的 AllToAll 为 2×4 的 4.79 倍，AllReduce 为 1.47 倍。改变布局还会改变本地参与卡数及 NCCL 选路，不能把差额都归为交换机延迟。
- 2×8 AllToAll 的 A/B 为 71.71 / 71.59，和[旧分配](../02.317-collective-model/README.md)的 71.58 接近。[PPU 四轮](../02.520-idle-collectives/reports/all_large.csv)为 298.35，约为本次 4.16 倍。物理互联域未对齐。2×8 ReduceScatter 的 288.64 / 236.25 波动明显，保留两轮，不把单次回升当成调优收益。
- 基线仅固定 IP 接口 eth0，NCCL 自选 RDMA 设备、算法、协议。首次预检因 worker 内部 SSH 带镜像版本字段 NCCL_VERSION 中止，未进入计时。排除这一元数据后重新启动，遇到其余继承的 NCCL 变量或非空 /etc/nccl.conf 则中止。单独的 28diagA 开启 INFO，检测到 GDRDMA、IB；常规组未打开日志，transport.txt 的 unverified 表示无日志证据。
- pre/post 是整组各端口的计数器快照，覆盖四种操作、校验、预热及同步。按 [NVIDIA 端口计数口径](https://docs.nvidia.com/doca/sdk/nvidia-doca-telemetry-service-guide.pdf#page=17)将差值乘 4 转字节。端口可能共享且计数器可能虚拟化。以正序为例，1×8 无显著发送增量，2×1、2×4、2×8 分别有 1、4、8 个端口出现 GB 级增量。只能说明整组有流量。
- 均分 AllToAll 的 2×8 每节点理论外发量为 8 × 1/2 × 每卡输入量。按基线计时折算约 286.61 GB/s，超出标称单向 200 GB/s。2×1 AllReduce 的有效吞吐也超过单端口 25 GB/s。暂不报告链路利用率。

## 复现

使用相同布局的双节点作业，共享 experiments 目录，在 master 进入本目录。依赖相邻的 02.314、02.316、02.5 与 02.520。按 02.314 的说明生成 topology 下的 master.json、worker.json 和 SHA256SUMS。确保脚本中解释器路径、网卡编号和 IP 接口适用。每次创建新输出目录，保留失败目录，不混入有效采样。

```bash
mkdir -p data
port=25401
for tag in 28diagA 18baseA 21baseA 24baseA 28baseA 28baseB 24baseB 21baseB 18baseB; do
    bash scripts/launch.sh "${tag:0:2}" "${tag:2:${#tag}-3}" "${tag: -1}" "$port" "$PWD/data/$tag" || exit 1
    port=$((port+1))
done
python3 -B scripts/analyze.py reports --base
```

仅归档清单与所列文件。private 中的主机信息、日志和同步标记不入库。复算使用 Python 3.10+，无需 GPU。每轮启动前每节点全部 8 卡连续三次检查，结束 4 秒后复查，计算进程为空、利用率为零且显存不超过 128 MiB。采样不能排除中间的干扰或其他作业的网络流量。

## 双节点调参

![每卡吞吐与两轮波动](reports/paths.svg)

每次只改变一个参数，2×8，256 MiB BF16，每卡有效 GB/s。NCCL 2.30.7 的 [环境变量说明](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/env.html) 和 [调优指南](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/troubleshooting/performance_and_tuning.html) 给出了默认 QP=1、CROSS_NIC=2 及拓扑条件。两者采用未设置变量的同一基线，没有声称显式设值已单独测量。

| 设置 | AllReduce | AllGather | ReduceScatter | AllToAll |
|---|---:|---:|---:|---:|
| 默认 |210.90|283.58|259.83|71.65|
| HCA 1 |23.05|44.52|46.18|11.75|
| HCA 2 |43.40|87.58|91.03|22.91|
| HCA 4 |170.32|167.11|173.40|30.46|
| HCA 8 |211.64|282.53|288.49|71.76|
| QP 2 |208.72|290.33|307.26|55.62|
| QP 4 |211.28|292.83|317.39|55.66|
| QP 8 |199.63|289.32|291.63|54.53|
| CROSS_NIC 0 |210.77|252.83|288.56|71.58|
| CROSS_NIC 1 |210.59|214.98|284.77|71.08|

1. 对 256 MiB AllToAll，保留默认选卡和默认 QP。开放全部 8 张网卡的表现接近默认。只开放部分设备时进程仍是 2×8，改变的是两台机器可用的 HCA 列表。对照中的 h4 仅开放编号 0–3，应考虑其余 GPU 到 NIC 的距离与负载分布，不能按网卡数线性外推。
2. QP=4 时，AllToAll 两轮均下降，合并降幅 22.32%。ReduceScatter 从 259.83 增至 317.39 GB/s，合并提高 22.15%。保守地用 QP=4 慢轮 316.67 对默认快轮 288.64，仍高 9.71%。但 QP=4 两轮中较差的 P90 为 1454 μs，默认 1380 μs，中位收益没有转化为尾延迟改善。结果适用于此微基准，不建议写入全局启动配置。
3. [全尺寸](reports/pairs.csv)中 QP=4 的 1 MiB AllToAll 两轮都优于对应基线，合并提高 15.52%；64 MiB 下降 19.96%。同一设置随消息大小改变排序。CROSS_NIC 的 0 和 1 均未改善 256 MiB AllToAll，不能从该结果推断交换机拓扑。
4. 只有两个独立进程组，A/B 反转用例和参数顺序，默认组先跑。网络共享负载和慢轮会影响差值。本次以网络路径为主，没有对算法、协议或 CTA 上限给出最优值。

### 参数组复算

先执行基线，再用同一循环按以下顺序替换 tag 列表并改用新端口。hN 表示前 N 张网卡的 1 号端口，qN 表示每连接 QP 数量，cN 指定 CROSS_NIC。21h1 是两节点各 1 卡、单 HCA 的额外对照。

```text
21h1A 28h1A 28h2A 28h4A 28h8A 28q2A 28q4A 28q8A 28c0A 28c1A
28c1B 28c0B 28q8B 28q4B 28q2B 28h8B 28h4B 28h2B 28h1B 21h1B
```

```bash
python3 -B scripts/analyze.py reports
python3 -B scripts/plot.py reports
```

## 单独核验 AllToAll

[长窗口数据](reports/audit.csv) · [双端原始值 A](data/28auditA/) · [双端原始值 B](data/28auditB/)

同一作业 2×8，以随机 BF16 输入和源、目的标记执行均分 AllToAll。每卡 256 MiB，两轮独立进程组各 3 窗，单窗 128 次。每窗后做反向交换及逐元素校验。每卡输入有一半发给对端，单节点单方向每窗逻辑负载为 8 × 0.5 × 256 MiB × 128 = 128 GiB，即 137.439 GB。两端各自读数，避免把同一批字节在收发两端重复累加。两个时钟分别取全体 rank 最大值。

| 检查 | 六个窗口的观测 |
|---|---|
| 最慢 rank 主机耗时 | 478.84–504.97 ms |
| 主机与 CUDA Event 最大耗时之差 | 每窗小于 0.1 ms |
| 每卡有效吞吐 | 68.04–71.76 GB/s |
| 每节点发送增量 | 约 140.35 GB，8 个端口均有增量 |
| 按逻辑负载和墙钟折算的节点单向速率 | 272.17–287.03 GB/s |

计数区间包含同步及两侧计时边界外的等待，不能把计数差额 2.1% 全归入协议开销。单项长窗复现了超标称的矛盾。两节点的 sysfs 均报 8×200 Gb/s。补查 master 的 ibstat 也报告八个 Rate 200，而 PCIe current_link_speed 为 Unknown、current_link_width 为 0。现有容器内数据无法解释差异，需由物理宿主或交换机侧确认端口映射、协商速率及同窗流量；不能把有效吞吐当作物理网卡实测峰值。

单项脚本没有重复写 SDK 文件，复算按同分配下两端的 topology 快照检查版本。重放时在本目录执行以下命令，A 和 B 使用相同的单项工作负载。

```bash
bash scripts/launch.sh 28 audit A 25601 "$PWD/data/28auditA"
bash scripts/launch.sh 28 audit B 25602 "$PWD/data/28auditB"
python3 -B scripts/analyze_audit.py reports
```
