# 02.9 · 双缓冲为什么要把等待放到后面？

先看[同一轮实验的两项对照](reports/results.md)。在相同的 128 线程上限下，提交下一块数据后马上等，耗时 1.719 ms。先计算当前块再等，耗时 1.146 ms。

![等待位置与吞吐](figures/pipeline.svg)

## 从上一课的屏障走到流水线

[02.8](../02.8-ppu-shared/README.md) 的第二道屏障让所有 warp 读完共享输入再覆盖它。这里把共享输入分成两个槽。第一步读槽 0 的同时可写槽 1，下一步反过来。每个槽保存 A 和 B 各一块。输出累加器跨越 256 次迭代。

| K 偏移 | 计算读哪个槽 | 下一份数据写到哪里 |
|---|---|---|
| 开始前 | 暂不计算 | K=0 放到槽 0，整块同步 |
| 0 | 槽 0 | K=16 放到槽 1 |
| 16 | 槽 1 | K=32 放到槽 0 |
| 32 | 槽 0 | K=48 放到槽 1 |
| … | … | … |
| 4080 | 槽 1 | 没有下一块，直接完成累加 |

沿着 [pipeline.cuh](scripts/pipeline.cuh#L54) 阅读 Mode=2 的路径：

1. 先装入第一块并同步。cur = (t / 16) & 1 在 0 和 1 间轮换，next = cur ^ 1 选择另一个槽。
2. [提交下一块](scripts/pipeline.cuh#L64)。每线程用 4 次 16 B 拷贝，提交一组。Mode=3 在提交后立刻等待，是本课的对照。
3. [读取当前块并乘加](scripts/pipeline.cuh#L71)。计算依赖 cur 的输入，与写入 next 的拷贝没有数据依赖。
4. [等待并同步](scripts/pipeline.cuh#L88)。wait_prior(0) 等本线程提交的拷贝组完成，随后 __syncthreads() 让所有线程完成本轮读写，才可交换槽位。两个动作各有用途。最后一轮没有新拷贝，跳过等待和交换，写回结果。

理想情况下，每步用时可以从搬运时间与计算时间之和靠近二者较大值。实际还要算同步、首尾步骤、资源占用和流水线调度成本。

## 复现

在本课目录下，保留相邻 02.3、02.5、02.7、02.8。Python 3.10+ 标准库即可校验归档并重建表与图，保留默认断言。

```bash
python3 scripts/analyze.py
python3 scripts/plot.py
```

在相同 PPU SDK 与 PyTorch 环境、空闲物理卡 7 上，确认 env.sh 与可见设备，串行运行到全新目录。

```bash
set -e
bash scripts/run.sh run-async async
bash scripts/run.sh run-extra extra
bash scripts/run.sh run-matched matched
```

分别把 SHA256SUMS 和所列文件放入独立副本的 data/async、data/extra、data/matched，再执行复算。原始采样不含二进制与主机追踪。

[实验计划](plan.md) · [计时程序](scripts/bench.cu) · [原始数据](data/) · [统计表](reports/matched.csv) · [资源与限制](reports/results.md)
