# 02.528 · 单机八卡对照梯度回调与参数更新

[全景图 D → E](../../docs/roadmap.md#按图定位) · [原实验](../02.470-ddp-hook-controls/README.md) · [事件定义](../02.527-ddp-update-timeline/README.md) · [对照计划](plan.md)

本课检验单机 NVLink 环境中，三桶方案是否也会出现最后一个通信回调提前、参数更新结束却更晚的现象。单机采样尚未完成。双机历史参照为 14 / 587，分母只包含三桶回调早于单桶的配对，全部记录共有 2464 对。

## 采集与离线复算

保留完整 experiments 目录。在单机 8 卡 Volcano 分配中，从本课目录执行以下命令。OUT 是一个尚不存在的绝对路径。启动脚本会核对单机分配、8 卡、NV18 拓扑和三次空闲记录。试验不会结束其他任务。每轮生成 SHA256SUMS，归档时排除 private 下的原始日志。

```bash
bash scripts/run.sh "$OUT"
python3 -B scripts/analyze.py --data "$OUT" --dest "$OUT/reports"
```

- [采样入口](scripts/bench.py) 调用 02.470 的通信回调和 02.468 的原始训练循环。用 [单机输入日程](scripts/plan.py) 将 8 卡分成 4 对。每对每步由一张卡准备 7168 行，另一张卡准备 1024 行，传递 3072 行后各算 4096 行，下一步交换角色。
- [复算脚本](scripts/analyze.py) 使用 02.527 的标记及配对定义。summary 按轮和整体计数，blocks 按块统计，events 保留同一 rank 的逐步差值，正数表示三桶提前。差值单位为 μs。另报两项差距都超过 10 μs 时的结果。
- timings 与 speed 记录逐窗最慢 rank 的整步墙钟和配对速度比。b 为原生 DDP，h 为未做逐桶打点的 Python 回调，v 为逐桶打点回调。速度比为单桶耗时除以三桶耗时，大于 1 表示三桶更快。窗口墙钟包含首步，设备事件对照剔除首步。
