# 02.32 · 什么时候需要把梯度舍入为 BF16？

前面的 ±1 数据适合检查依赖先后，本节引入随机分数，让每次舍入都可能改变结果。所有输入在计时前已经连续存储。四批权重梯度依旧是 dW=ΣGᵢᵀXᵢ。

[计划](plan.md) · [数据与计时](scripts/accuracy.cuh) · [形状和策略](scripts/bench.cu) · [误差与速度](reports/results.md)

| 方案 | GEMM 次数 | 输出和中间结果 |
|---|---:|---|
| beta32 | 4 | 每批 FP32 |
| join32 | 1 | 整体 FP32 |
| beta16 | 4 | 每批 BF16，写回后下一批再读 |
| pair16 | 2 | 两批一组，组间 BF16 |
| join16 | 1 | 整体 BF16 |
| final16 | 4 | 每批 FP32，另发一次转换内核输出 BF16 |

## 原始证据

每行对应一个形状和输入种子。dots 的每行依次为展平索引、独立 FP32 参考和四个由主机重算的 FP64 点积。每个策略第一轮记录对应输出点、全矩阵差值平方和与最大绝对差。全量参考的平方和为 ref2。所有轮均记录调用时间。原始矩阵可用同一环境及种子重新生成。存档提供全量误差归约值和抽样明细，未保存完整矩阵。

full_rel 为相对 reg4 的全量误差，sample_rel 为相对 CPU FP64 的抽样误差，reg4_rel 是参考内核本身的抽样误差。round_rel 只在模拟写回处舍入，未模拟库内部归约。mismatches 为模拟与实际输出不一致的抽样点数。每个形状每方案的 comparison.csv 对四个种子求和，runs.csv 则显示各输入及每构建的中位数。

在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库与 02.22 的分析依赖。复测时保留 02.3、02.5、02.17、02.18 的环境和头文件，在原分配的 ZW-M890P 卡 7 空闲时运行。使用新的归档目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
