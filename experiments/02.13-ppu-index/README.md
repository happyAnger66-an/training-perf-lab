# 02.13 · 写槽策略能在不同深度复用吗？

参见 [对照设计](plan.md)、[实测结果](reports/results.md)和[配置表](scripts/index_cases.cuh)。直接复用上一节的 [probe](../02.12-ppu-isa/scripts/probe.cuh) 和 02.10 [ring](../02.10-ppu-stages/scripts/stages.cuh)。均预取 S−1 个 K 步，保留最近 S−2 组。s 为原版，p 为通用模板，roll 为循环计数器，prev 由当前读槽反推写槽。比较同深度原始实现时使用 vs_ring，若要仅比较新模板内部的索引变化，使用 vs_template。

在本课目录执行以下命令。离线解析只用 Python 3.10+ 标准库，依赖同仓库 02.7 与 02.12 的解析代码。

```bash
python3 -B scripts/analyze.py
```

在原 SDK、原 ZW-M890P 7 号卡空闲、无其他计算任务时复测。保留 02.12 的所有编译依赖。下列路径均为新目录。

```bash
set -e
bash scripts/run.sh trial
bash scripts/run.sh verify repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import summarize; summarize(P("trial"),(42,43),P("trial.csv")); summarize(P("verify"),(142,143),P("verify.csv"))'
```
