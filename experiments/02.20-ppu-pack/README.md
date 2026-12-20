# 02.20 · 四批输入分散时，拼起来再乘是否值得？

[02.18](../02.18-ppu-dw/reports/results.md) 的理想合批要求四批输入已连续存放。本节保留同样的输入和初始梯度语义，改为从四对独立的 G 和 X 设备缓冲区读数据。每次调用都重新拼接，测量窗口覆盖设备上的拷贝与矩阵乘法。

| 策略 | 每组显式 D2D 拷贝 | GEMM 次数 | 需要的连续拼接空间 |
|---|---:|---:|---:|
| beta，逐批原地累加 | 0 | 4 | 0 |
| joined，输入本来连续 | 0 | 1 | 0 |
| pack2，两批为一组 | 8 | 2 | 4T(H+O) B |
| pack4，四批一起拼 | 8 | 1 | 8T(H+O) B |

pack2 先在同一流中拷贝前两批的 G 和 X，计算一次覆盖写入，再复用同一片拼接空间处理后两批，第二次 GEMM 取 beta=1。pack4 把八次拷贝都放在唯一一次 GEMM 前。两种拼接写入量相同，所需峰值工作区不同。

[计划](plan.md) · [采样代码](scripts/bench.cu) · [结果](reports/results.md)

## 复算与复测

Python 3.10+ 标准库，保留断言及 02.7、02.17、02.18 解析依赖。在本课目录运行。

```bash
python3 -B scripts/analyze.py
```

设备复测依赖 02.3、02.5、02.17、02.18 的 SDK 环境和头文件。确保原分配的 7 号 ZW-M890P 空闲且无竞争，保存到新目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
