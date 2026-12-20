# 02.40 · 需要 FP32 梯度时怎样放置四个微批

[设计和判据](plan.md) · [槽位更新](../02.39-ppu-dw-partials/scripts/partials.cuh) · [实测](scripts/bench.cu) · [速度与误差](reports/results.md)

设备代码依赖 02.32、02.34、02.39 的头文件。分析依赖 02.39 的复算函数。在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库与 02.22 的分析依赖。复测时保留 02.3、02.5、02.17、02.18 的环境和头文件，在原分配的 ZW-M890P 卡 7 空闲时运行。使用新的归档目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
