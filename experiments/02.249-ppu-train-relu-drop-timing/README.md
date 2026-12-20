# 02.249 · 训练误差继续降低时，提前降学习率能否改善留出误差

[计划](plan.md) · [内核](scripts/bench.cu) · [对照与精度](scripts/variants.py) · [结果](reports/results.md)

依赖 02.125、02.145、02.183、02.209、02.217、02.221、02.223、02.237、02.245、02.247、02.109、02.105、02.101、02.99、02.95、02.93、02.91、02.89、02.79、02.77、02.69、02.47、02.45、02.34、02.32 的完整脚本与头文件、PyTorch 2.13.0。在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库与 02.22 的分析依赖。复测时保留 02.3、02.5、02.17、02.18 的环境和头文件，在原分配的 ZW-M890P 卡 7 空闲时运行。使用新的归档目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
