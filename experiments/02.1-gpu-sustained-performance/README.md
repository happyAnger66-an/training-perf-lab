# 02.1 · H200 持续算力、时钟和功耗

相同的矩阵乘法，为什么刚启动的吞吐比长时间运行时高？这次在一张卡上同时记录 CUDA 耗时与 NVML 状态，观察吞吐、SM 时钟、功耗及限制标记的变化。

[分析报告](reports/h200-sustained-performance.md) · [每轮统计](reports/summary.csv) · [硬件与版本](data/device.json) · [计算窗口](data/windows.jsonl) · [监控采样](data/telemetry.jsonl)

## 执行与复算

在本课目录，使用提供 PyTorch CUDA、pynvml 和 nvidia-smi 的环境。选择单张空闲 GPU。脚本使用 NVML 物理索引，要求 CUDA 的可见卡与该索引对应。每次新建输出目录，避免覆盖归档。

```bash
set -e
run="../../runs/sustained-$(date +%Y%m%d-%H%M%S)"
CUDA_VISIBLE_DEVICES=7 python scripts/sustained_gemm.py "$run/data"
python scripts/analyze.py "$run"
```

复算仓库里的原始记录只需要 Python 标准库，直接运行 `python scripts/analyze.py`。分析器检查形状顺序、时长、时间戳、采样密度和每个窗口的吞吐，生成 CSV 和四张 SVG。归档数据保留单调时钟读数，仅对同一进程内的时间差有意义。

## 设计

- 依次测 4096、8192、16384 方阵，三轮循环移位，每种形状各占一次首位、中位和末位。每段至少 120 秒。预先执行 3 次矩阵乘法并暂停 3 秒，首个计时块不代表完全冷启动。
- 使用 BF16、连续布局、复用 A/B/C、每个窗口后同步 CUDA Event。三个尺寸每个窗口分别执行 512、64、8 次，相同运算量 2 × N³ × 次数。每个窗口约 0.1 秒。数据分配、下一组准备和结果有限性检查均在计时区外。
- 监控线程每约 100 ms 读取 SM 与显存频率、功耗、温度、利用率、事件掩码和计算进程集合。读数由设备按其自身频率更新。该协议在计算进程集合改变时中止，无法排除两个采样点之间的短暂干扰。
- 时间区间按窗口中点归属。持续吞吐定义为第 10 至 120 秒内总 FLOP 除以总 CUDA 秒数。前 10 秒留作启动对照。相同形状的三轮统计取中位数。图中每秒的值独立按三轮取中位数。
- 每段同时报告全段 CUDA 吞吐 overall 和含窗口间主机间隔的 wall。power_pct 为 NVML 软件功耗限制位在持续段的样本占比，thermal_pct 为软或硬温度限制位占比，brake_pct 为外部硬件功耗制动位占比。占比不能直接换算成性能损失。

NVML 读数解释见 NVIDIA [功耗接口](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) 和 [时钟事件](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlClocksEventReasons.html)。该代 GPU 的 nvmlDeviceGetPowerUsage 返回约 1 秒平均功耗。100 ms 轮询得到的是相邻重叠的读数，不能据此推断毫秒级的功耗峰值。
