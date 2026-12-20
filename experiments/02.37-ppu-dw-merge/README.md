# 02.37 · 四个微批的 dW 只在最后转一次 BF16

[02.36](../02.36-ppu-lt-output/reports/results.md) 的混合输出遇到库限制。这里保留兼容库的 FP32 输出，把最后一项单独算出，再比较两种合并方式。

[计划](plan.md) · [设备代码](scripts/merge.cuh) · [验证与计时](scripts/bench.cu) · [结果](reports/results.md)

另依赖 02.32 的 accuracy.cuh 和 02.34 的 cast.cuh。在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库与 02.22 的分析依赖。复测时保留 02.3、02.5、02.17、02.18 的环境和头文件，在原分配的 ZW-M890P 卡 7 空闲时运行。使用新的归档目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
