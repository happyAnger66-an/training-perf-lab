# 02.21 · 四个微批错峰就绪，应该等齐吗？

把 [02.20](../02.20-ppu-pack/reports/results.md) 全部输入就绪的假设放宽。先测同流各组成本，再用假设的输入时间回放关键路径。每个数字代表本次处理的微批个数。例如 211 先拼第一、二批，随后分别累加第三、第四批。四批有三个可切分的位置，共八种分法。

[预设方案](plan.md) · [采样程序](scripts/bench.cu) · [结论与时间线](reports/results.md) · [实测段耗时](reports/stages.csv) · [模型区间](reports/ranges.csv)

Python 3.10+ 标准库，在本目录执行。保留仓库内 02.7、02.17、02.18 的分析依赖，启用默认断言。

```bash
python3 -B scripts/analyze.py
python3 -B scripts/plot.py
```

复测需要 02.3、02.5、02.17、02.18 的环境和头文件。先确认原分配的 ZW-M890P 7 号卡空闲，使用新目录保存两次独立编译的结果。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```
