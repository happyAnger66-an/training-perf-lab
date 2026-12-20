# 02.5 · PPU 与 H200 的同条件 GEMM 对照

[实验分析](reports/findings.md) · [十种形状对比图](figures/profile.svg) · [原始数据](data/) · [前一课的 PPU Roofline](../02.4-ppu-m890p/README.md)

沿用此前 H200 标注，设备显示 L20X、计算能力 9.0，具体 SKU 未独立核实。本次采集 ZW-M890P 的结果，H200 取自同仓库历史记录。本文所有倍数均为 H200 吞吐除以 PPU 吞吐。

## 在本地复算

在仓库根目录运行，使用 Python 3.10+ 标准库，保留默认断言。脚本会校验三份 SHA-256 清单和各实验的采样结构。依赖相邻课次中的脚本、H200 原始数据和 02.4 的 PPU 持续样本及模型。

```bash
cd experiments/02.5-ppu-gemm
python3 scripts/analyze.py
python3 scripts/communication.py
python3 scripts/plot.py
python3 scripts/check.py
python3 scripts/predict.py --m 256 --world 16 --op all_reduce
```

预测器固定 K=N=4096。GEMM 计时取十种已测 M 的中位数，其他 M 只返回 Roofline 估计。通信按相同规模曲线分段线性插值，超出 64 KiB 至 256 MiB 会报错。AllGather 按每卡输出字节数查表，其余按每卡输入查表。假设计算和通信串行。各卡本地维度固定，不模拟全局矩阵的 TP 切分。

## 在新集群复测

在共享目录准备一份本仓库的独立副本，使用 02.4 的 PPU SDK、PyTorch 和 PCCL 环境，确保 4 台各 8 卡独占。主机的 /etc/hosts 中需要三个可免密 SSH 登录的 worker 名称，按名称排序。核对 [SDK 路径](scripts/env.sh)、eth0 和端口 29861、29862、29864、29872。单卡使用 master 物理 7 号，运行前取消继承的设备重映射。各阶段必须串行，参数使用全新的目录名。

```bash
set -e
cd experiments/02.5-ppu-gemm
bash scripts/run.sh measurements
bash scripts/comm.sh communication
bash scripts/check16.sh verification
```

首次实验分阶段执行，归档脚本已合并命令。只保留各输出目录中 SHA256SUMS 列出的脱敏文件及清单，分别对应本课 data、data/comm、data/check16。编译产物和含环境标识的日志留在采集端。不要覆盖原始归档。复算时保持这三个数据目录的相对结构。

| 实验 | 采集代码 | 输出 |
|---|---|---|
| 01 长预热、02 交叉预热 | [collect.py](scripts/collect.py) 调用 [01 原脚本](../01-gemm/scripts/gemm.py) | [长预热](reports/long.csv) · [交叉预热](reports/warmup.csv) |
| 02.1 持续算力 | [复算脚本](scripts/analyze.py) 读取 02.1 和 02.4 | [分时段数据](reports/steady.csv) |
| 02.2 分形状计时与内核 | [计时](scripts/collect.py) · [原追踪脚本](../02.2-ncu/scripts/activity.py) | [十种形状](reports/profile.csv) |
| 02.3 五个 GEMM 版本 | [编译与采集](scripts/run.sh) · [原版源码](../02.3-cuda-gemm/scripts/bench.cu) | [两次独立编译](reports/native.csv) |
| 8、16、32 卡通信 | [启动](scripts/comm.sh) · [测试](scripts/collectives.py) | [四种集合通信](reports/comm.csv) |
| 16 卡串联验证 | [启动](scripts/check16.sh) · [验证算子](../02.4-ppu-m890p/scripts/validate.py) | [误差](reports/check16.json) |
