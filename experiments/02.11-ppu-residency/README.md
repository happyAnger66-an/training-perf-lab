# 02.11 · 每块多预留 256 字节会怎样？

[上一课](../02.10-ppu-stages/reports/results.md)的 6 级和 7 级流水线同时改变了预取距离、代码和共享内存用量。本课固定 6 级，让启动参数单独控制共享内存预留量。

```cpp
ring<6><<<dim3(32,32),128,cfg.extra>>>(a,b,c,n,n);
```

前两个启动参数固定网格和线程数。第三个参数指定每个线程块额外预留的动态共享内存字节数。计算内核只访问原来的静态数组。对同一内核，改变第三个参数不增加输入数据量，也不发起新的加载。

- 静态 62,976 B 加 2,560 B，合计 65,536 B，4 块共 262,144 B。
- 静态 62,976 B 加 2,816 B，合计 65,792 B，4 块共 263,168 B。

只多申请 256 B，就足以让四块合计多出 1 KiB。两次启动的运行时驻留上限从 4 块降到 3 块。这个边界来自本次内核的实测，不能据此确定整颗芯片的物理容量。

[假设与判据](plan.md) · [启动对照](scripts/residency.cuh) · [共享计时程序](../02.10-ppu-stages/scripts/bench.cu) · [原始数据](data/) · [完整结果](reports/results.md)

## 复算和复测

在本课目录使用 Python 3.10+ 标准库复算。保留 02.7 的解析器和默认断言。

```bash
python3 -B scripts/analyze.py
```

在 ZW-M890P 的 7 号卡空闲、节点无其他计算任务、02.5 环境脚本适配时运行下列命令。脚本复用 02.3、02.8、02.9、02.10 的源码，目标目录须不存在。重新统计时只需将新目录传给 analyze，无需覆盖已归档的数据。

```bash
bash scripts/run.sh repeat
python3 -B -c 'from pathlib import Path; from scripts.analyze import analyze; analyze(Path("repeat"), Path("repeat/summary.csv"))'
```
