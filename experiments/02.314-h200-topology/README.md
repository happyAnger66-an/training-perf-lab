# 02.314 · 双节点 H200 拓扑

[计划](plan.md) · [Master](data/master.json) · [Worker](data/worker.json) · [结果](reports/results.md) · [汇总表](reports/summary.csv)

在本课目录用 Python 3.10+ 校验归档并复算，无需 GPU。

```bash
python3 -B scripts/analyze.py | diff -u reports/summary.csv -
```

重采时在有权访问的双节点 Volcano 作业上，用能访问 PyTorch、nvidia-smi 和 RDMA sysfs 的解释器，在各节点分别执行对应命令。采集器核对分配及角色，只输出选定字段。使用新的输出目录，保留原始归档。

```bash
# Master
python3 -B scripts/collect.py master > "$OUT/master.json"
# Worker
python3 -B scripts/collect.py worker > "$OUT/worker.json"
# 两份 JSON 汇集到同一目录后
(cd "$OUT" && sha256sum master.json worker.json > SHA256SUMS)
python3 -B scripts/analyze.py "$OUT"
```

分析器面向 2×8 卡、每节点 8 个独立单端口 mlx5 设备的布局，检查 GPU 邻接对称性和一对一 PIX 映射。端口速率按十进制换算，状态不为 ACTIVE 的端口不计入合计。
