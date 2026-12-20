# 02.12 · 为什么同样计算 16 次 MMA，4 级反而慢？

[上节对照](../02.11-ppu-residency/reports/results.md)排除了单纯预留更多共享内存的解释。这次先把 3 级和 4 级的实际每块总量配平到 41 KiB，再查看设备执行的代码。对照思路和结果见[计划](plan.md)、[报告](reports/results.md)。

## 如何读一轮循环

在[设备指令](data/isa.txt)中找 `@_Z4ringILi4E` 开头的段。相对地址 0x1000 有回跳指令，目标为 0xa10。这个构建中相邻指令间隔为 8 字节，回跳偏移按 20 位带符号数解释。用下一条地址加偏移量核对边界：

```text
0x1008 + (0xfff41 - 0x100000) × 8 = 0xa10
```

可在循环内找到一次提交、16 条 MMA、等待和屏障。循环前还有预填提交。静态区间包含尾部排空与正常路径的两个等待分支，二者不会在同一次迭代同时执行。不要用整段指令条数或相对地址推算周期。换构建时要重新确认跳转与寄存器。

## 写槽为什么可以向前找一格

固定 4 级，在算第 i 块时，提交第 i+3 块。下面两种选择指向同一块共享内存。

```cpp
int cur = step % 4;
int dst = (step + 3) % 4;             // p4
int equivalent = cur == 0 ? 3 : cur-1; // prev4
```

| i | 当前读槽 | 下一次提交的数据块 | 写槽 |
|---|---:|---:|---:|
| 0 | 0 | 3 | 3 |
| 1 | 1 | 4 | 0 |
| 2 | 2 | 5 | 1 |
| 3 | 3 | 6 | 2 |

写槽仍靠上一轮的块内屏障确保所有线程已读完。改变表达式会改变生成的指令，实际收益要测。具体实现见 [probe.cuh](scripts/probe.cuh)。

## 复算

保留同仓库 02.7 的解析器，使用 Python 3.10+，不要关闭断言。在本课目录运行以下命令。

```bash
python3 -B scripts/analyze.py
```

脚本校验两轮 SHA-256、输入种子和所有计时窗，核对追踪、主循环和各对照的指令差异。在同一 SDK 与原设备、7 号卡空闲且无竞争进程时可另建目录重新采集。保留 02.3、02.5、02.8、02.9、02.10 的脚本和源码。

```bash
set -e
bash scripts/run.sh new-first
bash scripts/run.sh new-repeat repeat
mkdir new-first/reports new-repeat/reports
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new-first"),P("new-first/reports")); analyze(P("new-repeat"),P("new-repeat/reports"),(142,143))'
```
