# 02.2 · 观察一次 torch.mm 启动了哪些 Kernel

[GPU 执行模型：用 128 个 Block 推导 18.75% 的驻留上界](execution-model.md)

[实验报告](reports/kernel-profile.md) · [十种形状统计](reports/summary.csv) · [脱敏原始记录](data/) · [脚本](scripts/)

## 复算已有结果

从本课目录运行，复算仅依赖 Python 标准库。

```bash
(cd data && sha256sum -c SHA256SUMS)
python scripts/analyze.py
```

## 在空闲 GPU 上重新采集

需要 PyTorch CUDA、pynvml、可采集 CUDA 活动的 PyTorch Profiler。选择单卡，确认没有其他计算任务。新结果放在独立目录中。

```bash
set -e
export CUDA_VISIBLE_DEVICES=7
out="../../runs/ncu-$(date +%Y%m%d-%H%M%S)"
bash scripts/run.sh "$out"
python scripts/analyze.py "$out"
```

采集期间的 CUDA Event 计时与 Profiler 独立执行。主 Kernel 若发生变化，先检查归约名称、资源分配和启动顺序，尤其是每次调用包含的 Kernel 数量。

## 需要硬件计数器的部分

在具备 GPU 性能计数器访问权限的环境使用 `CUDA_VISIBLE_DEVICES=7 bash scripts/ncu.sh "$out/ncu"`。该入口用 NVTX 选中预热后的一次调用，保留默认运行频率与缓存状态。计数器可能需要多次重放，需关注缓存状态差异。检查输出是否包含有效值后再解释 Tensor 管线活跃度、实测 Warp 占用率、DRAM 读写字节、L2 命中率和网格波次。

本次 Nsight Compute CLI 2025.3.1 在 M=64 上的指标采集以及单独的 LaunchStats/Occupancy 尝试均返回 [ERR_NVGPUCTRPERM](https://developer.nvidia.com/ERR_NVGPUCTRPERM)，见[错误摘录](data/ncu-errors.txt)。未改变驱动权限。本目录的硬件资源上限来自 PyTorch 设备属性，资源快照由同一张卡的独立查询整理，命令见 scripts/resources.py。
