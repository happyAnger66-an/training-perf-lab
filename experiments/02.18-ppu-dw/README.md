# 02.18 · 如何把四个微批的权重梯度加起来

四个微批分别有 Gᵢ[T,O] 和 Xᵢ[T,H]。它们对同一层权重的梯度贡献为 dW = Σᵢ Gᵢᵀ Xᵢ，结果是 O×H 的 FP32 矩阵。本节只计算和，不执行平均或损失缩放。

| 路径 | 计算方式 | 需要同时持有全部输入吗 |
|---|---|---|
| separate | 首批写 dW，后面逐批写 tmp，再执行 dW += tmp | 否 |
| beta | 首批 beta=0，后面每批使用 beta=1 让库接收已有的 dW | 否 |
| joined | 沿 T 维连续存放输入，以归约长度 4T 做一次矩阵乘 | 是 |

前两条路径都可在每批就绪时消费。合批利用了分块矩阵乘法的恒等式。若训练按微批依次做完反向、释放激活，保留 X 和 G 等待合批会延长张量生命周期。在梯度分桶、通信重叠或上游还未完成时也要单独评估等待成本。

[假设](plan.md) · [实现](scripts/bench.cu) · [计时](../02.17-ppu-linear/scripts/linear.cuh) · [结果](reports/results.md)

## 复算和复测

本课复用 02.17 的计时、校验函数和 02.3 的 reg4 参考实现。用 Python 3.10+ 标准库在此目录复算，保留断言与 02.7 解析器。

```bash
python3 -B scripts/analyze.py
```

同一 PPU SDK、7 号卡独占空闲和 02.5 环境脚本可用时，在新目录复测。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
