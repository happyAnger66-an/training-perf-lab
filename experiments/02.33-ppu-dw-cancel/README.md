# 02.33 · 四批梯度相互抵消时会怎样？

[02.32](../02.32-ppu-dw-rounding/reports/results.md) 观察独立的随机贡献。本课让第三批抵消第一批、第四批抵消第二批的大部分。新增 reorder16，以 1、3、2、4 读取四批，仍逐批写 BF16。

[预设方案](plan.md) · [构造输入](scripts/bench.cu) · [误差与速度](reports/results.md) · [残差比例](reports/residual.csv)

本课复用 02.32 的精度夹具与原始数据格式，另可执行 `python3 -B scripts/plot.py` 读取两课的结果生成对比图。

在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库与 02.22 的分析依赖。复测时保留 02.3、02.5、02.17、02.18 的环境和头文件，在原分配的 ZW-M890P 卡 7 空闲时运行。使用新的归档目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
