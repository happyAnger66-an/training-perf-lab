# 02.4 · 四节点 ZW-M890P 性能建模

先读[对比报告](reports/ppu.md)，再用 [Python 估算器](scripts/predict.py) 改变每张卡的矩阵形状和通信规模。[上节手写 GEMM](../02.3-cuda-gemm/README.md) · [H200 Roofline](../02-roofline/README.md) · [H200 持续性能](../02.1-gpu-sustained-performance/README.md)

## 在仓库根目录离线复算

Python 3.10+ 标准库即可。保留相邻的 H200 课次。分析脚本会先检查 SHA-256、样本数、计时和设备清单，再生成 CSV 和模型。不要使用 Python 的 -O 模式。

```bash
cd experiments/02.4-ppu-m890p
python scripts/analyze.py
python scripts/plot.py
python scripts/predict.py --m 256 --n 4096 --k 4096 --world 8 --op all_reduce
python scripts/predict.py --m 256 --n 4096 --k 4096 --world 32 --op all_reduce
```

输入的 M、N、K 均为每个 rank 的本地维度。省略 --op 仅估算 GEMM。通信输入取 BF16 输出矩阵的大小。all_gather 按每卡汇聚完的字节数查表，因此会先乘以卡数。all_to_all 采用等分。只在同一组规模的实测消息区间内做分段线性插值，无重叠串行时间等于经验 Roofline 时间加通信时间。输入维度变化会改变工作量，固定本地形状切换卡数只比较通信开销。对于采样过的固定权重形状，calibrated_serial_us 还提供以实际单卡时间替换计算模型的估计，其他形状该字段为 null。

## 重新采集

需要 4 台独占节点，每台 8 卡。主节点能通过 /etc/hosts 中的三个 worker 名称免密登录，所有节点共享相同的绝对路径。使用本次镜像的 PPU SDK、PCCL、torchrun 和 eth0。脚本假定没有额外的设备重映射。运行前检查 [job.sh](scripts/job.sh) 的库路径和端口。脚本检查占用，不负责停止服务。

只把 scripts 目录复制到共享盘的全新实验目录中，保留仓库内原始数据。在 master 的新实验目录运行以下命令。每阶段成功后再继续，避免并发干扰。

```bash
set -e
bash scripts/nodes.sh single
bash scripts/nodes.sh steady
bash scripts/nodes.sh comm8
bash scripts/nodes.sh comm32
bash scripts/nodes.sh check8
bash scripts/nodes.sh check32
bash scripts/nodes.sh repeat8
bash scripts/nodes.sh repeat32
(cd data && sha256sum inventory-*.json single-*.jsonl steady-*.jsonl sensors-*.jsonl rank-*.jsonl check-*.jsonl repeat-*.jsonl > manifests.sha256)
```

把新 data 目录放到另一份课次副本下，运行 python scripts/analyze.py /绝对路径/training-perf-lab/experiments 指定 H200 参照路径，再用 plot.py 重绘。logs 含运行时诊断信息，留在集群。

## 文件说明

| 原始记录 | 测量内容 | 汇总 |
|---|---|---|
| [inventory-0.json](data/inventory-0.json) 等 | 每机 8 卡的空闲快照、驱动和机内拓扑 | [实验条件](reports/ppu.md) |
| [single-0.jsonl](data/single-0.jsonl) 等 | 每节点 7 号卡，逐次设备事件计时，单位 ms | [single.csv](reports/single.csv) |
| [steady-0.jsonl](data/steady-0.jsonl) 等 | 方阵边长、开始秒、结束秒、批内次数、批设备时间 ms | [steady.csv](reports/steady.csv) |
| [sensors-0.jsonl](data/sensors-0.jsonl) 等 | 本机单调时钟秒、功耗 W、温度 °C、利用率 %、核心和显存频率 MHz | [steady.csv](reports/steady.csv) |
| [rank-32-00.jsonl](data/rank-32-00.jsonl) 等 | 每卡复制、计算抽测与 32 卡集合通信，单位 μs/次 | [screen.csv](reports/screen.csv) |
| [rank-8-00.jsonl](data/rank-8-00.jsonl) 等 | 8 卡集合通信，各窗口取最慢 rank | [8、32 卡汇总](reports/collective.csv) · [模型参数](reports/model.json) |
| [check-32-00.jsonl](data/check-32-00.jsonl) 等 | 两轮独立的 2 MiB GEMM 接 AllReduce 验证 | [预测误差](reports/validation.csv) |

节点 0 是 master，节点 1 至 3 按 worker 名称排序。跨节点时 rank = 节点序号 × 8 + 本地卡号。单调时钟只在本机内对齐。CSV 中的 ratio 表示 PPU 吞吐除以同项 H200 吞吐。
