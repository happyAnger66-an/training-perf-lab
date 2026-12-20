# 02.10 · 多级流水线要预取多远？

沿用[上节](../02.9-ppu-pipeline/README.md)的 4×4 分块、128 线程上限和推迟等待。实测见[报告](reports/results.md)。[首轮](data/sweep/)测 1～6 级，[扩展轮](data/extend/)复测并加到 8 级。两轮都包含 02.8 和 02.9 的原始版本作为对照。下图使用扩展轮数据。

![多级流水线吞吐](figures/stages.svg)

## 以 3 级为例

一个缓冲槽保存一次 K 步所需的 A 和 B。槽 0、1、2 轮流使用，输入块编号乘 16 对应实际 K 偏移。

| 步骤 | 读哪个槽计算 | 提交新搬运 | 下一步开始前必须就绪 |
|---|---|---|---|
| 预填 | 暂不计算 | 同步装入块 0，异步提交块 1 | 块 0 |
| 第 0 步 | 槽 0，块 0 | 块 2 → 槽 2 | 块 1 |
| 第 1 步 | 槽 1，块 1 | 块 3 → 槽 0 | 块 2 |
| 第 2 步 | 槽 2，块 2 | 块 4 → 槽 1 | 块 3 |
| 第 3 步 | 槽 0，块 3 | 块 5 → 槽 2 | 块 4 |

对照 [stages.cuh](scripts/stages.cuh)，当前读第 step 块时提交第 step+S−1 块，槽号为块号对 S 取余。稳态计算完成后执行 `__pipeline_wait_prior(S-2)`，允许最新 S−2 组继续在途。3 级只需要下一块就绪，更新的一组可以继续搬。随后用 `__syncthreads()` 确保所有线程都已读完当前槽、准备好下一槽，当前槽才可安全复用。

1 级只有一个槽，读取前必须等待当前搬运，下一写入前还需等全块读完。2 级计算后等待全部已提交组。末尾没有新的合法输入时停止提交，保守地排空剩余组。这个实现针对完整 4096³，固定 256 个 K 步。

## 复现

从本课目录执行，保留同仓库 02.3、02.5、02.7、02.8 与 02.9。离线使用 Python 3.10+ 标准库，保留默认断言。

```bash
python3 scripts/analyze.py
python3 scripts/plot.py
```

在空闲的 ZW-M890P 物理 7 号卡上，确认 02.5 环境路径、SDK 与 PyTorch 一致后按顺序运行到新目录。

```bash
set -e
bash scripts/run.sh run-sweep sweep
bash scripts/run.sh run-extend extend
```

在单独副本中，将每轮 SHA256SUMS 和所列文件分别放入 data/sweep、data/extend 再离线复算。默认主实验使用前六级，扩展开关再加 7、8 级，两轮独立统计。首轮采集时还未加扩展开关。不要覆盖原有归档。

[计划](plan.md) · [计时程序](scripts/bench.cu) · [追踪程序](scripts/trace.py) · [首轮统计](reports/sweep.csv) · [扩展轮统计](reports/extend.csv)
