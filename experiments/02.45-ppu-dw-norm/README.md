# 02.45 · 训练梯度的 L2 统计和定比缩放

[计划](plan.md) · [内核](scripts/bench.cu) · [框架基线和校验](scripts/bench.py) · [结果](reports/results.md)

设备复测依赖 PyTorch 2.13.0、02.32 与 02.34 头文件。使用默认流。复算依赖 02.32 的通用函数。在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库与 02.22 的分析依赖。复测时保留 02.3、02.5、02.17、02.18 的环境和头文件，在原分配的 ZW-M890P 卡 7 空闲时运行。使用新的归档目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
