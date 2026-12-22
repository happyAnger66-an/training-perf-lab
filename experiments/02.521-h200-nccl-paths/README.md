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

