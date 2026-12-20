# 02.17 · 一层线性变换，三种矩阵乘法

令 X[T,H] 为展平后的输入，W[O,H] 为权重，G[T,O] 为上游梯度。三者均按行连续存储。对不带偏置的线性层，前向与反向各项的计算量都是 2THO FLOP，但参与归约的维度不同。

| 操作 | 公式 | 输出 | 归约长度 | 按列主序传入库的两个操作数、标志与 leading dimension |
|---|---|---|---|---|
| 前向 | Y = X Wᵀ | T × O | H | W, T, H 和 X, N, H |
| 输入梯度 | dX = G W | T × H | O | W, N, H 和 G, N, O |
| 权重梯度 | dW = Gᵀ X | O × H | T | X, N, H 和 G, T, O |

表中标志 T 表示转置，N 表示按原方向使用。行主序数组用列主序解释时看到的是转置视图，因此交换左右矩阵，并要求库计算输出的转置。最后的数字是物理存储中的行跨度。这样就能使用原始缓冲区，无需在调用前自行生成连续的转置副本。

[实验计划](plan.md) · [三种 GEMM 的实测](reports/results.md) · [库调用与物理转置](scripts/linear.cuh) · [计时和校验](scripts/bench.cu)

## 复算和复测

在本课目录执行。Python 3.10+ 标准库复用 02.7 的 SHA-256 校验器，需要保留断言。

```bash
python3 -B scripts/analyze.py
```

确认当前 ZW-M890P 分配与 7 号卡空闲，无其他计算进程，保留 02.3 参考实现和 02.5 SDK 环境脚本，使用新目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
