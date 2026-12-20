# 02.16 · 单次和连续发射能复现相同的结论吗？

[上一节](../02.15-ppu-grid/reports/results.md)观察到块数从 31 变成 32 再到 33，两个五级 GEMM 内核的相对性能突然变化。固定 M=128、K=4096，N 每增加 128 就多一个输出块。本节密集采样 24～48 块，补测 8、16、56、64 块。

![不同计时窗口](figures/windows.svg)

[计划](plan.md) · [完整报告](reports/results.md) · [计时入口](../02.14-ppu-shapes/scripts/bench.cu) · [网格定义](scripts/grid.cuh) · [原始数据](data/)

## 复算与复测

在本课目录运行，使用 Python 3.10+ 标准库。保留 02.14 的解析依赖和原始归档。采集器复用 02.14 的设备代码，每种窗口重新编译。事件之间只改连续提交次数，除以次数后再算单次时延。

```bash
python3 -B scripts/analyze.py
python3 -B scripts/plot.py
```

在相同 SDK 和空闲的 7 号 ZW-M890P 上，可按下列方法另存数据。参数是一个尚不存在的目录。校验会比较四次构建与 02.14 的内核反汇编，并检查配对的形状、种子和执行顺序。

```bash
set -e
bash scripts/run.sh new
mkdir new/reports
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new"),P("new/reports"))'
```
