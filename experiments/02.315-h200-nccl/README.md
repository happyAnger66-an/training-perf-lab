# 02.315 · 单节点 NCCL 带宽

[实验计划](plan.md) · [双轮采样](data/) · [8 卡补测计划](check8.md) · [补测采样](check8/) · [分析](reports/results.md)

在课次目录用 Python 3.10 复算。两套数据均含 SHA-256 清单，第一份分析还会读取 [02.5 的 PPU 基线](../02.5-ppu-gemm/reports/comm.csv)。

```bash
python3.10 -B scripts/analyze.py
python3.10 -B scripts/compare8.py | diff -u reports/check8.csv -
```

在同样的空闲 8 卡节点上重新采集时，需要包含 [02.5 计时函数](../02.5-ppu-gemm/scripts/collectives.py) 的完整实验目录。使用装有相应 PyTorch 的 python3，在本课目录指定新的绝对输出路径。每次运行独占同一把锁。若显存、进程或拓扑不符，请先检查分配。

```bash
set -e
out="$PWD/runs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
timeout -k 10s 480s bash scripts/run.sh "$out/data"
timeout -k 8s 300s bash scripts/check8.sh "$out/check8"
```

`auto` 表示不指定算法及协议，`Ring` 表示设置 NCCL_ALGO=Ring。NCCL 默认路径未通过 trace 核实。两个脚本使用 PyTorch 分布式 API，按 NCCL Tests 公式计算带宽。PyTorch 2.14.1 对部分沿用的 API 发出弃用提示。
