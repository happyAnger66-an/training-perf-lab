# 02.312 · 双卡梯度归约和反向计算重叠

[预先计划](plan.md) · [代码](scripts/overlap.py) · [原始 A](data/measure/) · [原始 B](data/replicate/) · [分析](reports/results.md)

## 复算

在本课目录运行 Python 3.10+。离线复算只用标准库，校验清单、设备信息和记录完整性后重建 CSV。

```bash
python3 -B scripts/analyze.py
python3 -B scripts/plot.py
```

## 复测

仅在获分配的同配置 ZW-M890P 空闲节点执行，要求原仓库完整目录、SDK 2.2.1-184ee6、PyTorch 2.13.0 和 6、7 号卡，PCCL 双卡通信和 torchrun。预留至少 2 GiB 可写文件空间和足够的主机内存。各次独立输出，禁止与其他作业重叠。以下命令在课次目录执行，复测不会覆盖已归档的数据。

```bash
set -e
mkdir -p ../../runs
dest=$(mktemp -d "../../runs/02.312.XXXXXXXX")
mkdir "$dest/data"
export dest
(
    flock -n 9
    timeout 235 bash scripts/run.sh "$dest/data/measure" 42
    timeout 235 bash scripts/run.sh "$dest/data/replicate" 142
) 9>../../.night-perf.lock
python3 -B - <<'PY'
from pathlib import Path
from runpy import run_path
import os
m = run_path("scripts/analyze.py")
root = Path(os.environ["dest"]).resolve()
rows = m["collect"](root)
m["write"](root/"reports/summary.csv", list(m["summarize"](rows)))
PY
```

两进程的追踪仅保留核名称、相对时间、流编号。
