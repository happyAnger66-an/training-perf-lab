# 02.49 · 裁剪副本的设备标量广播

[设计与判据](plan.md) · [写出对照](scripts/output.py) · [向量内核](../02.47-ppu-dw-clip/scripts/bench.cu) · [结果](reports/results.md)

依赖 02.47 的完整脚本及头文件、PyTorch 2.13.0。在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库与 02.22 的分析依赖。复测时保留 02.3、02.5、02.17、02.18 的环境和头文件，在原分配的 ZW-M890P 卡 7 空闲时运行。使用新的归档目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
