# 02.34 · 加速 dW 的最后一次 BF16 转换

[02.32](../02.32-ppu-dw-rounding/reports/results.md) 的 final16 每次把 128 MiB 的 FP32 权重梯度转换为 64 MiB 的 BF16。保留四次相同的 FP32 更新，对比标量基线、每线程处理四个或八个元素的路径。

[方案](plan.md) · [转换内核](scripts/cast.cuh) · [完整测量](scripts/bench.cu) · [实测结果](reports/results.md)

本课复用 02.32 的头文件与分析依赖。仅适用于连续、16 字节对齐、元素数是 8 的倍数的输入和输出。

在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库与 02.22 的分析依赖。复测时保留 02.3、02.5、02.17、02.18 的环境和头文件，在原分配的 ZW-M890P 卡 7 空闲时运行。使用新的归档目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
