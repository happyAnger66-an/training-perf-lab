# 02.8 · 第二道屏障到底在等谁？

[上一课](../02.7-ppu-tiling/README.md)每个 warp 各自取输入。这一课固定每 warp 的 4×4 分块，让四个 warp 协作搬一次输入。先读[实验报告](reports/results.md)，再对照[内核](scripts/shared.cuh)。

![吞吐和同步指令](figures/shared.svg)

## 跟着一个线程读代码

以无填充向量版为例。每个 block 计算 128×128 的 C，K 方向每步推进 16。需要 A 的 128×16 和 B 的 16×128，共 4096 个 BF16。平均每线程搬 32 个元素，即 64 字节。

1. [协作搬运](scripts/shared.cuh#L46)中 Width=8。线程 0 的 q 先为 0、后为 1024。每次各搬 A 和 B 的 8 个连续元素。第一轮搬两边的第 0 行开头，第二轮搬 A 的第 64 行和 B 的第 8 行开头，行号均从 0 算。总共四条 16 字节加载。
2. [第一道屏障](scripts/shared.cuh#L52)保证所有人写完，才能读取共享的 as、bs。随后各 warp 读取 4 个 A 和 4 个 B 片段。
3. [第二道屏障的两个候选位置](scripts/shared.cuh#L62)由编译期常量二选一。Early 为真时，先等所有 warp 读完，再做 16 次矩阵乘加。否则先乘加再同步。两者都把下一轮共享写入排在所有当前轮共享读取之后。
4. [输出](scripts/shared.cuh#L74)在 256 个 K 步完成后才写回全局内存。MMA 自身累加的是 fc。

## 复算与复测

从本课目录执行，保留同仓库 02.3、02.5、02.6、02.7。离线复算只需 Python 3.10+，保留默认断言。

```bash
python3 scripts/analyze.py
python3 scripts/plot.py
```

在同版 PPU SDK 和 PyTorch、空闲物理卡 7 上，确认 02.5 环境路径后使用新目录顺序执行。初次采集的七项逻辑保留在默认分支，extra 另编译十项，两个程序各自包含对照。

```bash
set -eo pipefail
bash scripts/run.sh run-main main
bash scripts/run.sh run-extra extra
source ../02.5-ppu-gemm/scripts/env.sh
mkdir run-isa
hgobjdump --dump-isa run-extra/bench | python3 scripts/fingerprint.py > run-isa/fingerprint.csv
(cd run-isa && sha256sum fingerprint.csv > SHA256ISA)
```

在独立副本的 data/main、data/extra、data/isa 分别放入对应校验清单及所列文件，再执行复算。勿覆盖原记录。机器码摘要取自 hgobjdump 打印的指令字节，不含符号名、操作数文本或宿主二进制。

[实验计划](plan.md) · [原始采样](data/) · [计时程序](scripts/bench.cu) · [扩展组数据](reports/extra.csv) · [屏障核查表](reports/barriers.csv)
