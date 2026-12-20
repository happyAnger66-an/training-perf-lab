# Training Performance Lab

用 H200 和 PPU 学习分布式训练性能建模。每一课先写下预测，再运行实验，最后用测量结果解释误差。

主线阅读为 Animesh Jain 的 [What Is the Fastest Way to Train Kimi K3 on 512 GB300s?](https://anijain2305.github.io/posts/kimi-k3-roofline/)。原文的 GB300 数据用于理解方法，各设备的性能参数以本地实测为准。

## 第一次运行

在仓库根目录执行。使用 Python 3.10+ 和与设备驱动匹配的 PyTorch。ZW-M890P 的 PPU SDK、PyTorch 兼容层与 PCCL 环境见 [02.4](experiments/02.4-ppu-m890p/README.md)。

```bash
# 无加速卡也能检查计算公式和输出格式
python -m unittest discover -s tests -v
python experiments/01-gemm/scripts/gemm.py --device cpu --dtype float32 --m 32 --n 64 --k 128 --repeat 3

# 在空闲的 H200 上运行第一课
bash experiments/01-gemm/run.sh
```

[第一课实验说明](experiments/01-gemm/README.md) · [学习路线](docs/roadmap.md) · [实验记录模板](reports/template.md)

## 实验档案

| 课次 | 测量代码 | 原始采样 | 结果 |
|---|---|---|---|
| [01 GEMM](experiments/01-gemm/README.md) | [脚本](experiments/01-gemm/scripts/) | [数据](experiments/01-gemm/data/) | [正式复测](experiments/01-gemm/reports/worker-gemm-clean.md) |
| [02 Roofline](experiments/02-roofline/README.md) | [脚本](experiments/02-roofline/scripts/) | [数据](experiments/02-roofline/data/) | [分析](experiments/02-roofline/reports/worker-roofline.md) · [H200 官方对比](experiments/02-roofline/reports/h200-comparison.md) |
| [02.1 持续算力](experiments/02.1-gpu-sustained-performance/README.md) | [脚本](experiments/02.1-gpu-sustained-performance/scripts/) | [数据](experiments/02.1-gpu-sustained-performance/data/) | [分析](experiments/02.1-gpu-sustained-performance/reports/h200-sustained-performance.md) |
| [02.2 Kernel 分析](experiments/02.2-ncu/README.md) | [脚本](experiments/02.2-ncu/scripts/) | [数据](experiments/02.2-ncu/data/) | [分析](experiments/02.2-ncu/reports/kernel-profile.md) |
| [02.3 手写 GEMM](experiments/02.3-cuda-gemm/README.md) | [脚本](experiments/02.3-cuda-gemm/scripts/) | [实测数据](experiments/02.3-cuda-gemm/data/) | [实测对照](experiments/02.3-cuda-gemm/reports/h200.md) |
| [02.4 四节点 PPU](experiments/02.4-ppu-m890p/README.md) | [脚本](experiments/02.4-ppu-m890p/scripts/) | [数据](experiments/02.4-ppu-m890p/data/) | [与 H200 对比及通信建模](experiments/02.4-ppu-m890p/reports/ppu.md) |
| [02.5 PPU 对照实验](experiments/02.5-ppu-gemm/README.md) | [脚本](experiments/02.5-ppu-gemm/scripts/) | [原始数据](experiments/02.5-ppu-gemm/data/) | [GEMM、集合通信与 16 卡预测验证](experiments/02.5-ppu-gemm/reports/findings.md) |
| [02.6 PPU 行跨度与复用](experiments/02.6-ppu-stride/README.md) | [脚本](experiments/02.6-ppu-stride/scripts/) | [原始数据](experiments/02.6-ppu-stride/data/) | [测量与内核追踪](experiments/02.6-ppu-stride/reports/results.md) |
| [02.7 PPU 分块拐点](experiments/02.7-ppu-tiling/README.md) | [脚本](experiments/02.7-ppu-tiling/scripts/) | [原始采样与指令](experiments/02.7-ppu-tiling/data/) | [驻留上限与溢出证据](experiments/02.7-ppu-tiling/reports/results.md) |
| [02.8 PPU 共享内存与同步](experiments/02.8-ppu-shared/README.md) | [脚本](experiments/02.8-ppu-shared/scripts/) | [原始采样与指令](experiments/02.8-ppu-shared/data/) | [向量搬运、填充与第二道屏障](experiments/02.8-ppu-shared/reports/results.md) |
| [02.9 PPU 双缓冲与软件流水线](experiments/02.9-ppu-pipeline/README.md) | [内核与脚本](experiments/02.9-ppu-pipeline/scripts/) | [采样与指令](experiments/02.9-ppu-pipeline/data/) | [等待位置与编译资源](experiments/02.9-ppu-pipeline/reports/results.md) |
| [02.10 PPU 多级流水线](experiments/02.10-ppu-stages/README.md) | [环形缓冲内核](experiments/02.10-ppu-stages/scripts/stages.cuh) | [1～8 级原始数据](experiments/02.10-ppu-stages/data/) | [流水线深度与吞吐](experiments/02.10-ppu-stages/reports/results.md) |
| [02.11 PPU 驻留对照](experiments/02.11-ppu-residency/README.md) | [同内核启动参数](experiments/02.11-ppu-residency/scripts/residency.cuh) | [原始采样](experiments/02.11-ppu-residency/data/) | [64 KiB 两侧的对照](experiments/02.11-ppu-residency/reports/results.md) |
| [02.12 PPU 指令分析](experiments/02.12-ppu-isa/README.md) | [对照内核](experiments/02.12-ppu-isa/scripts/probe.cuh) | [指令和采样](experiments/02.12-ppu-isa/data/) | [等待、地址与复验](experiments/02.12-ppu-isa/reports/results.md) |
| [02.13 PPU 索引迁移](experiments/02.13-ppu-index/README.md) | [测试配置](experiments/02.13-ppu-index/scripts/index_cases.cuh) | [两轮数据](experiments/02.13-ppu-index/data/) | [四至六级交叉对照](experiments/02.13-ppu-index/reports/results.md) |
| [02.14 PPU 形状与库基线](experiments/02.14-ppu-shapes/README.md) | [计时内核](experiments/02.14-ppu-shapes/scripts/bench.cu) | [两次构建](experiments/02.14-ppu-shapes/data/) | [M 和 K 对吞吐的影响](experiments/02.14-ppu-shapes/reports/results.md) |
| [02.15 PPU 网格形状](experiments/02.15-ppu-grid/README.md) | [形状列表](experiments/02.15-ppu-grid/scripts/grid.cuh) | [原始计时](experiments/02.15-ppu-grid/data/) | [同块数对照](experiments/02.15-ppu-grid/reports/results.md) |
| [02.16 PPU 计时窗口](experiments/02.16-ppu-windows/README.md) | [交叉采样脚本](experiments/02.16-ppu-windows/scripts/run.sh) | [原始数据](experiments/02.16-ppu-windows/data/) | [单次与连续发射](experiments/02.16-ppu-windows/reports/results.md) |
| [02.17 训练线性层布局](experiments/02.17-ppu-linear/README.md) | [GEMM 与转置](experiments/02.17-ppu-linear/scripts/linear.cuh) | [双构建计时](experiments/02.17-ppu-linear/data/) | [转置成本与复用](experiments/02.17-ppu-linear/reports/results.md) |
| [02.18 PPU 权重梯度累加](experiments/02.18-ppu-dw/README.md) | [微批对照](experiments/02.18-ppu-dw/scripts/bench.cu) | [原始计时](experiments/02.18-ppu-dw/data/) | [累加与合批](experiments/02.18-ppu-dw/reports/results.md) |
| [02.19 PPU 累加追踪](experiments/02.19-ppu-beta-trace/README.md) | [设备追踪](experiments/02.19-ppu-beta-trace/scripts/trace.py) | [设备事件](experiments/02.19-ppu-beta-trace/data/) | [7 个内核与 4 个内核](experiments/02.19-ppu-beta-trace/reports/results.md) |
| [02.20 PPU 微批拼接](experiments/02.20-ppu-pack/README.md) | [设备内拷贝与合批](experiments/02.20-ppu-pack/scripts/bench.cu) | [两次独立构建](experiments/02.20-ppu-pack/data/) | [计入拼接开销的收益](experiments/02.20-ppu-pack/reports/results.md) |
| [02.21 PPU 微批到达间隔](experiments/02.21-ppu-arrival/README.md) | [八种分组计时](experiments/02.21-ppu-arrival/scripts/bench.cu) | [两次独立构建](experiments/02.21-ppu-arrival/data/) | [实测分段与错峰回放](experiments/02.21-ppu-arrival/reports/results.md) |
| [02.22 PPU 上游与 dW 双流](experiments/02.22-ppu-producer/README.md) | [每批依赖与提前拷贝](experiments/02.22-ppu-producer/scripts/bench.cu) | [两次独立构建](experiments/02.22-ppu-producer/data/) | [实测关键路径与预测偏差](experiments/02.22-ppu-producer/reports/results.md) |
| [02.23 PPU 双流追踪](experiments/02.23-ppu-overlap/README.md) | [设备区间采集](experiments/02.23-ppu-overlap/scripts/trace.py) | [两次独立构建](experiments/02.23-ppu-overlap/data/) | [分解批内与批间间隙](experiments/02.23-ppu-overlap/reports/results.md) |
| [02.24 PPU 直写合批布局](experiments/02.24-ppu-direct/README.md) | [改变 G 输出地址与 X 拷贝顺序](experiments/02.24-ppu-direct/scripts/bench.cu) | [两次独立构建](experiments/02.24-ppu-direct/data/) | [两段实测及缓冲开销](experiments/02.24-ppu-direct/reports/results.md) |
| [02.25 PPU 拷贝追踪](experiments/02.25-ppu-copy-trace/README.md) | [逐次拷贝与就绪事件](experiments/02.25-ppu-copy-trace/scripts/trace.py) | [两次独立构建](experiments/02.25-ppu-copy-trace/data/) | [提前搬运的实际区间交集](experiments/02.25-ppu-copy-trace/reports/results.md) |
| [02.26 PPU 双梯度交付](experiments/02.26-ppu-backward/README.md) | [四微批 dX 和 dW 的顺序](experiments/02.26-ppu-backward/scripts/bench.cu) | [两次独立构建](experiments/02.26-ppu-backward/data/) | [首个 dX 与最终完成时间](experiments/02.26-ppu-backward/reports/results.md) |
| [02.27 PPU 双梯度调度](experiments/02.27-ppu-gradient-order/README.md) | [首批优先与末端分流](experiments/02.27-ppu-gradient-order/scripts/bench.cu) | [两次独立构建](experiments/02.27-ppu-gradient-order/data/) | [双梯度就绪先后与总时间](experiments/02.27-ppu-gradient-order/reports/results.md) |
| [02.28 PPU 双梯度追踪](experiments/02.28-ppu-gradient-trace/README.md) | [末端内核区间分解](experiments/02.28-ppu-gradient-trace/scripts/trace.py) | [两次独立构建](experiments/02.28-ppu-gradient-trace/data/) | [分流交集和内核时长](experiments/02.28-ppu-gradient-trace/reports/results.md) |
| [02.29 PPU 同次时标核对](experiments/02.29-ppu-markers/README.md) | [配对事件与内核](experiments/02.29-ppu-markers/scripts/trace.py) | [两次独立构建](experiments/02.29-ppu-markers/data/) | [首批梯度时标差异](experiments/02.29-ppu-markers/reports/results.md) |
| [02.30 PPU 下游 ReLU 反向](experiments/02.30-ppu-relu/README.md) | [同流与另流消费梯度](experiments/02.30-ppu-relu/scripts/consumer.cuh) | [两次独立构建](experiments/02.30-ppu-relu/data/) | [消费启动与中间标记](experiments/02.30-ppu-relu/reports/results.md) |
| [02.31 PPU 跨流提交顺序](experiments/02.31-ppu-submit/README.md) | [真实反向消费者](experiments/02.31-ppu-submit/scripts/consumer.cuh) | [两次独立构建](experiments/02.31-ppu-submit/data/) | [固定输入的长尾与次序](experiments/02.31-ppu-submit/reports/results.md) |
| [02.32 PPU 梯度写回精度](experiments/02.32-ppu-dw-rounding/README.md) | [随机分数与 FP64 抽检](experiments/02.32-ppu-dw-rounding/scripts/bench.cu) | [两次独立构建](experiments/02.32-ppu-dw-rounding/data/) | [BF16 舍入次数与速度](experiments/02.32-ppu-dw-rounding/reports/results.md) |
| [02.33 PPU 梯度近抵消](experiments/02.33-ppu-dw-cancel/README.md) | [受控的相反贡献](experiments/02.33-ppu-dw-cancel/scripts/bench.cu) | [两次独立构建](experiments/02.33-ppu-dw-cancel/data/) | [舍入误差和累加顺序](experiments/02.33-ppu-dw-cancel/reports/results.md) |
| [02.34 PPU 向量转换](experiments/02.34-ppu-cast/README.md) | [连续 FP32 至 BF16](experiments/02.34-ppu-cast/scripts/bench.cu) | [两次独立构建](experiments/02.34-ppu-cast/data/) | [转换和整组时间](experiments/02.34-ppu-cast/reports/results.md) |
| [02.35 PPU 写回追踪](experiments/02.35-ppu-dw-trace/README.md) | [库调用及转换](experiments/02.35-ppu-dw-trace/scripts/trace.cu) | [两次独立构建](experiments/02.35-ppu-dw-trace/data/) | [内核时间差分解](experiments/02.35-ppu-dw-trace/reports/results.md) |
| [02.36 PPU Lt 混合输出](experiments/02.36-ppu-lt-output/README.md) | [末步更新与执行验证](experiments/02.36-ppu-lt-output/scripts/bench.cu) | [两次独立构建](experiments/02.36-ppu-lt-output/data/) | [查询与执行状态分开核验](experiments/02.36-ppu-lt-output/reports/results.md) |
| [02.37 PPU 末次梯度增量](experiments/02.37-ppu-dw-merge/README.md) | [累加、分离与融合](experiments/02.37-ppu-dw-merge/scripts/bench.cu) | [两次独立构建](experiments/02.37-ppu-dw-merge/data/) | [额外 128 MiB 换 1.065～1.104×](experiments/02.37-ppu-dw-merge/reports/results.md) |
| [02.38 PPU 末次梯度核追踪](experiments/02.38-ppu-merge-trace/README.md) | [逐次核对第四个 GEMM](experiments/02.38-ppu-merge-trace/scripts/trace.cu) | [两次独立构建](experiments/02.38-ppu-merge-trace/data/) | [节省约 160 μs，后处理多约 48 μs](experiments/02.38-ppu-merge-trace/reports/results.md) |
| [02.39 PPU 分槽累加再转 BF16](experiments/02.39-ppu-dw-partials/README.md) | [分数与近抵消输入](experiments/02.39-ppu-dw-partials/scripts/bench.cu) | [两次独立构建](experiments/02.39-ppu-dw-partials/data/) | [实测四槽提速 1.183～1.311×](experiments/02.39-ppu-dw-partials/reports/results.md) |
| [02.40 PPU 分槽 FP32 输出](experiments/02.40-ppu-dw-fp32/README.md) | [六形状与输入拼接](experiments/02.40-ppu-dw-fp32/scripts/bench.cu) | [两次独立构建](experiments/02.40-ppu-dw-fp32/data/) | [四槽 1.099～1.231×，两槽未稳定提速](experiments/02.40-ppu-dw-fp32/reports/results.md) |
| [02.41 PPU 分槽归约追踪](experiments/02.41-ppu-partial-trace/README.md) | [两种输出的尾部开销](experiments/02.41-ppu-partial-trace/scripts/trace.cu) | [两次独立构建](experiments/02.41-ppu-partial-trace/data/) | [两槽收益消耗在何处](experiments/02.41-ppu-partial-trace/reports/results.md) |
| [02.42 PPU 双流分槽交付](experiments/02.42-ppu-partial-arrival/README.md) | [四批实际到达与求和](experiments/02.42-ppu-partial-arrival/scripts/bench.cu) | [两次独立构建](experiments/02.42-ppu-partial-arrival/data/) | [G4 提前，尾部延长](experiments/02.42-ppu-partial-arrival/reports/results.md) |
| [02.43 PPU 两流分槽追踪](experiments/02.43-ppu-partial-overlap/README.md) | [就绪间隔、内核与尾部](experiments/02.43-ppu-partial-overlap/scripts/instrument.py) | [两次独立构建](experiments/02.43-ppu-partial-overlap/data/) | [完成时长接近，分界仍有偏差](experiments/02.43-ppu-partial-overlap/reports/results.md) |
| [02.44 PPU 第四批事件配对](experiments/02.44-ppu-partial-markers/README.md) | [同次事件与内核](experiments/02.44-ppu-partial-markers/scripts/instrument.py) | [两次独立构建](experiments/02.44-ppu-partial-markers/data/) | [五种形状的尾部方向反转](experiments/02.44-ppu-partial-markers/reports/results.md) |
| [02.45 PPU 梯度范数和定比缩放](experiments/02.45-ppu-dw-norm/README.md) | [合并归约首遍与副本写出](experiments/02.45-ppu-dw-norm/scripts/bench.cu) | [两次独立构建](experiments/02.45-ppu-dw-norm/data/) | [同一 GEMM 下的两条基线](experiments/02.45-ppu-dw-norm/reports/results.md) |
| [02.46 PPU 梯度范数追踪](experiments/02.46-ppu-norm-trace/README.md) | [框架归约、写出与融合](experiments/02.46-ppu-norm-trace/scripts/trace.py) | [两次独立构建](experiments/02.46-ppu-norm-trace/data/) | [分离基线与融合本身的贡献](experiments/02.46-ppu-norm-trace/reports/results.md) |
| [02.47 PPU 按本张量范数裁剪副本](experiments/02.47-ppu-dw-clip/README.md) | [动态比例与向量输出](experiments/02.47-ppu-dw-clip/scripts/bench.cu) | [两次独立构建](experiments/02.47-ppu-dw-clip/data/) | [归约内计算系数节省约 10～12 μs](experiments/02.47-ppu-dw-clip/reports/results.md) |
| [02.48 PPU 裁剪系数追踪](experiments/02.48-ppu-clip-trace/README.md) | [四个标量内核与写出](experiments/02.48-ppu-clip-trace/scripts/trace.py) | [两次独立构建](experiments/02.48-ppu-clip-trace/data/) | [尺寸变化下的固定开销](experiments/02.48-ppu-clip-trace/reports/results.md) |
| [02.49 PPU 裁剪系数广播](experiments/02.49-ppu-dw-broadcast/README.md) | [仅替换末尾写出](experiments/02.49-ppu-dw-broadcast/scripts/output.py) | [两次独立构建](experiments/02.49-ppu-dw-broadcast/data/) | [同一范数与系数下比较三种写法](experiments/02.49-ppu-dw-broadcast/reports/results.md) |
| [02.50 PPU 广播乘法归因](experiments/02.50-ppu-broadcast-trace/README.md) | [追踪实际转换路径](experiments/02.50-ppu-broadcast-trace/scripts/trace.py) | [两次独立构建](experiments/02.50-ppu-broadcast-trace/data/) | [最后一步解释绝大部分差额](experiments/02.50-ppu-broadcast-trace/reports/results.md) |
| [02.51 PPU 多梯度联合裁剪](experiments/02.51-ppu-dw-global-clip/README.md) | [逐张量、设备指针表与预分配](experiments/02.51-ppu-dw-global-clip/scripts/multi.py) | [两次独立构建](experiments/02.51-ppu-dw-global-clip/data/) | [64 个投影共用一个缩放系数](experiments/02.51-ppu-dw-global-clip/reports/results.md) |
| [02.52 PPU 多梯度裁剪追踪](experiments/02.52-ppu-global-trace/README.md) | [逐项拆解 197 与 3 个内核](experiments/02.52-ppu-global-trace/scripts/trace.py) | [两次独立构建](experiments/02.52-ppu-global-trace/data/) | [独立地址表写出仍较慢](experiments/02.52-ppu-global-trace/reports/results.md) |
| [02.53 PPU 独立梯度写出](experiments/02.53-ppu-dw-table-copy/README.md) | [按值传参与展开 1/2/4 组向量](experiments/02.53-ppu-dw-table-copy/scripts/bench.cu) | [两次独立构建](experiments/02.53-ppu-dw-table-copy/data/) | [四向量把后处理降到约 168 μs](experiments/02.53-ppu-dw-table-copy/reports/results.md) |
| [02.54 PPU 写出展开归因](experiments/02.54-ppu-table-trace/README.md) | [核对参数与写出网格](experiments/02.54-ppu-table-trace/scripts/trace.py) | [两次独立构建](experiments/02.54-ppu-table-trace/data/) | [写出内核解释超过 97% 节省](experiments/02.54-ppu-table-trace/reports/results.md) |
| [02.55 PPU 共享 X 的多投影](experiments/02.55-ppu-dw-shared-x/README.md) | [按列拼接后一次 GEMM](experiments/02.55-ppu-dw-shared-x/scripts/shared.py) | [两次独立构建](experiments/02.55-ppu-dw-shared-x/data/) | [四投影变慢，64 投影提速 1.779×](experiments/02.55-ppu-dw-shared-x/reports/results.md) |
| [02.56 PPU 共享输入拼接追踪](experiments/02.56-ppu-shared-trace/README.md) | [核对实际拷贝和 GEMM](experiments/02.56-ppu-shared-trace/scripts/trace.py) | [两次独立构建](experiments/02.56-ppu-shared-trace/data/) | [拼接时间相近，节省取决于原投影](experiments/02.56-ppu-shared-trace/reports/results.md) |
| [02.57 PPU 投影拼接形状扫描](experiments/02.57-ppu-dw-pack-sweep/README.md) | [连续、独立和显式拼接](experiments/02.57-ppu-dw-pack-sweep/scripts/shared.py) | [两次独立构建](experiments/02.57-ppu-dw-pack-sweep/data/) | [首个过线 P 从 16 降至 4](experiments/02.57-ppu-dw-pack-sweep/reports/results.md) |
| [02.58 PPU 拼接转折点追踪](experiments/02.58-ppu-pack-sweep-trace/README.md) | [逐核分解](experiments/02.58-ppu-pack-sweep-trace/scripts/trace.py) | [两次独立构建](experiments/02.58-ppu-pack-sweep-trace/data/) | [四投影节约量为何反转](experiments/02.58-ppu-pack-sweep-trace/reports/results.md) |
| [02.59 PPU 上游写列切片](experiments/02.59-ppu-dw-strided-g/README.md) | [BF16 步长与连续输出](experiments/02.59-ppu-dw-strided-g/scripts/bench.cu) | [两次独立构建](experiments/02.59-ppu-dw-strided-g/data/) | [计入生产 G 后的全链时间](experiments/02.59-ppu-dw-strided-g/reports/results.md) |
| [02.60 PPU 列切片逐核追踪](experiments/02.60-ppu-strided-g-trace/README.md) | [上游与归约](experiments/02.60-ppu-strided-g-trace/scripts/trace.py) | [两次独立构建](experiments/02.60-ppu-strided-g-trace/data/) | [64 个小 GEMM 的额外归约](experiments/02.60-ppu-strided-g-trace/reports/results.md) |
| [02.61 PPU 每步拼上游权重](experiments/02.61-ppu-dw-pack-q/README.md) | [上游 Q 重拼代价](experiments/02.61-ppu-dw-pack-q/scripts/weights.py) | [两次独立构建](experiments/02.61-ppu-dw-pack-q/data/) | [16、64 路含重拼仍获益](experiments/02.61-ppu-dw-pack-q/reports/results.md) |
| [02.62 PPU 重拼 Q 核时间](experiments/02.62-ppu-pack-q-trace/README.md) | [重拼和独立归约](experiments/02.62-ppu-pack-q-trace/scripts/trace.py) | [两次独立构建](experiments/02.62-ppu-pack-q-trace/data/) | [四投影拼接开销可能超过节约量](experiments/02.62-ppu-pack-q-trace/reports/results.md) |
| [02.63 PPU 独立输入批量投影](experiments/02.63-ppu-dw-batched-g/README.md) | [批量直写与重排](experiments/02.63-ppu-dw-batched-g/scripts/bench.cu) | [两次独立构建](experiments/02.63-ppu-dw-batched-g/data/) | [直写对逐路 10/12 点过线](experiments/02.63-ppu-dw-batched-g/reports/results.md) |
| [02.64 PPU 批量直写的核时间](experiments/02.64-ppu-batched-g-trace/README.md) | [单核与重排对照](experiments/02.64-ppu-batched-g-trace/scripts/trace.py) | [两次独立构建](experiments/02.64-ppu-batched-g-trace/data/) | [核数与真实重排成本](experiments/02.64-ppu-batched-g-trace/reports/results.md) |
| [02.65 PPU 分散输入指针批量](experiments/02.65-ppu-dw-pointer-g/README.md) | [指针表与堆叠](experiments/02.65-ppu-dw-pointer-g/scripts/bench.cu) | [两次独立构建](experiments/02.65-ppu-dw-pointer-g/data/) | [刷新设备地址和复制输入的开销](experiments/02.65-ppu-dw-pointer-g/reports/results.md) |
| [02.66 PPU 指针批量逐核追踪](experiments/02.66-ppu-pointer-g-trace/README.md) | [重传地址与堆叠](experiments/02.66-ppu-pointer-g-trace/scripts/trace.py) | [两次独立构建](experiments/02.66-ppu-pointer-g-trace/data/) | [单核未必比四次更快](experiments/02.66-ppu-pointer-g-trace/reports/results.md) |
| [02.67 PPU 不等宽投影分组](experiments/02.67-ppu-dw-width-groups/README.md) | [同宽合批与单支直写](experiments/02.67-ppu-dw-width-groups/scripts/bench.cu) | [两次独立构建](experiments/02.67-ppu-dw-width-groups/data/) | [33 分支过线与 BF16 舍入复算](experiments/02.67-ppu-dw-width-groups/reports/results.md) |
| [02.68 PPU 不等宽分组核实测](experiments/02.68-ppu-width-groups-trace/README.md) | [按宽度与签名拆解](experiments/02.68-ppu-width-groups-trace/scripts/trace.py) | [两次独立构建](experiments/02.68-ppu-width-groups-trace/data/) | [合批后仍可能有独立归约](experiments/02.68-ppu-width-groups-trace/reports/results.md) |
| [02.69 PPU 两级裁剪精度](experiments/02.69-ppu-dw-clip-precision/README.md) | [末级与两级 FP64 对照](experiments/02.69-ppu-dw-clip-precision/scripts/bench.cu) | [两次独立构建](experiments/02.69-ppu-dw-clip-precision/data/) | [复验 6797 和 6 处舍入差异](experiments/02.69-ppu-dw-clip-precision/reports/results.md) |
| [02.70 PPU 裁剪精度核时间](experiments/02.70-ppu-clip-precision-trace/README.md) | [归约分级与写出](experiments/02.70-ppu-clip-precision-trace/scripts/trace.py) | [两次独立构建](experiments/02.70-ppu-clip-precision-trace/data/) | [额外开销的主要来源](experiments/02.70-ppu-clip-precision-trace/reports/results.md) |
| [02.71 PPU 裁剪压力样本](experiments/02.71-ppu-clip-stress/README.md) | [排列与乘积舍入](experiments/02.71-ppu-clip-stress/scripts/bench.cu) | [两次独立构建](experiments/02.71-ppu-clip-stress/data/) | [两级求和后仍有写出差异](experiments/02.71-ppu-clip-stress/reports/results.md) |
| [02.72 PPU 单次舍入核时间](experiments/02.72-ppu-clip-stress-trace/README.md) | [同精度归约与写出](experiments/02.72-ppu-clip-stress-trace/scripts/trace.py) | [两次独立构建](experiments/02.72-ppu-clip-stress-trace/data/) | [额外开销来自副本转换](experiments/02.72-ppu-clip-stress-trace/reports/results.md) |
| [02.73 PPU 单次舍入优化](experiments/02.73-ppu-clip-single-round/README.md) | [打包与中点检查](experiments/02.73-ppu-clip-single-round/scripts/bench.cu) | [两次独立构建](experiments/02.73-ppu-clip-single-round/data/) | [稀少边界加速和密集中点退化](experiments/02.73-ppu-clip-single-round/reports/results.md) |
| [02.74 PPU 中点修正逐核对照](experiments/02.74-ppu-clip-single-round-trace/README.md) | [固定归约看写出](experiments/02.74-ppu-clip-single-round-trace/scripts/trace.py) | [两次独立构建](experiments/02.74-ppu-clip-single-round-trace/data/) | [候选密度和写出时间](experiments/02.74-ppu-clip-single-round-trace/reports/results.md) |
| [02.75 PPU 写出向量宽度](experiments/02.75-ppu-clip-vector/README.md) | [每线程 4、8、16 项](experiments/02.75-ppu-clip-vector/scripts/bench.cu) | [两次独立构建](experiments/02.75-ppu-clip-vector/data/) | [同场原始参考与单次舍入开销](experiments/02.75-ppu-clip-vector/reports/results.md) |
| [02.76 PPU 转换工作量逐核复验](experiments/02.76-ppu-clip-vector-trace/README.md) | [验证不同写出网格](experiments/02.76-ppu-clip-vector-trace/scripts/trace.py) | [两次独立构建](experiments/02.76-ppu-clip-vector-trace/data/) | [每线程十六项的退化定位](experiments/02.76-ppu-clip-vector-trace/reports/results.md) |
| [02.77 PPU 原地梯度裁剪](experiments/02.77-ppu-clip-inplace/README.md) | [PyTorch 与双输出对照](experiments/02.77-ppu-clip-inplace/scripts/bench.cu) | [两次独立构建](experiments/02.77-ppu-clip-inplace/data/) | [原地 FP32 和 BF16 副本](experiments/02.77-ppu-clip-inplace/reports/results.md) |
| [02.78 PPU 原地双写逐核分解](experiments/02.78-ppu-clip-inplace-trace/README.md) | [归约与缩放追踪](experiments/02.78-ppu-clip-inplace-trace/scripts/trace.py) | [两次独立构建](experiments/02.78-ppu-clip-inplace-trace/data/) | [双写节约量及框架路径](experiments/02.78-ppu-clip-inplace-trace/reports/results.md) |
| [02.79 PPU 单参数梯度裁剪](experiments/02.79-ppu-clip-foreach/README.md) | [默认与显式 foreach](experiments/02.79-ppu-clip-foreach/scripts/shared.py) | [两次独立构建](experiments/02.79-ppu-clip-foreach/data/) | [单张量的开关收益](experiments/02.79-ppu-clip-foreach/reports/results.md) |
| [02.80 PPU 单张量 foreach 追踪](experiments/02.80-ppu-clip-foreach-trace/README.md) | [逐核时间](experiments/02.80-ppu-clip-foreach-trace/scripts/trace.py) | [两次独立构建](experiments/02.80-ppu-clip-foreach-trace/data/) | [关闭后归约快而缩放慢](experiments/02.80-ppu-clip-foreach-trace/reports/results.md) |
| [02.81 PPU 多参数梯度裁剪](experiments/02.81-ppu-clip-views/README.md) | [列表与连续缓冲](experiments/02.81-ppu-clip-views/scripts/views.py) | [两次独立构建](experiments/02.81-ppu-clip-views/data/) | [4 到 16 个视图间反转](experiments/02.81-ppu-clip-views/reports/results.md) |
| [02.82 PPU 多参数裁剪追踪](experiments/02.82-ppu-clip-views-trace/README.md) | [逐核时间](experiments/02.82-ppu-clip-views-trace/scripts/trace.py) | [两次独立构建](experiments/02.82-ppu-clip-views-trace/data/) | [256 参数关闭后 520 个事件](experiments/02.82-ppu-clip-views-trace/reports/results.md) |
| [02.83 PPU 单梯度混合路径](experiments/02.83-ppu-clip-hybrid/README.md) | [普通归约和多张量乘法](experiments/02.83-ppu-clip-hybrid/scripts/shared.py) | [两次独立构建](experiments/02.83-ppu-clip-hybrid/data/) | [32 到 64 MiB 间发生反转](experiments/02.83-ppu-clip-hybrid/reports/results.md) |
| [02.84 PPU 混合路径追踪](experiments/02.84-ppu-clip-hybrid-trace/README.md) | [分尺寸核时间](experiments/02.84-ppu-clip-hybrid-trace/scripts/trace.py) | [两次独立构建](experiments/02.84-ppu-clip-hybrid-trace/data/) | [32 到 128 MiB 缩放差值与全链相符](experiments/02.84-ppu-clip-hybrid-trace/reports/results.md) |
| [02.85 PPU 分散梯度裁剪](experiments/02.85-ppu-clip-scatter/README.md) | [直接访问与打包](experiments/02.85-ppu-clip-scatter/scripts/scatter.py) | [两次独立构建](experiments/02.85-ppu-clip-scatter/data/) | [去除打包约快两倍](experiments/02.85-ppu-clip-scatter/reports/results.md) |
| [02.86 PPU 分散裁剪追踪](experiments/02.86-ppu-clip-scatter-trace/README.md) | [逐核时间](experiments/02.86-ppu-clip-scatter-trace/scripts/trace.py) | [两次独立构建](experiments/02.86-ppu-clip-scatter-trace/data/) | [打包拆回合计约 127 μs](experiments/02.86-ppu-clip-scatter-trace/reports/results.md) |
| [02.87 PPU 梯度地址轮换](experiments/02.87-ppu-clip-refresh/README.md) | [缓存与重建](experiments/02.87-ppu-clip-refresh/scripts/refresh.py) | [两次独立构建](experiments/02.87-ppu-clip-refresh/data/) | [256 参数逐个核对增加约 24 μs](experiments/02.87-ppu-clip-refresh/reports/results.md) |
| [02.88 PPU 地址重建追踪](experiments/02.88-ppu-clip-refresh-trace/README.md) | [传输与展开](experiments/02.88-ppu-clip-refresh-trace/scripts/trace.py) | [两次独立构建](experiments/02.88-ppu-clip-refresh-trace/data/) | [64 参数额外设备工作约 3 μs](experiments/02.88-ppu-clip-refresh-trace/reports/results.md) |
| [02.89 PPU 裁剪与 AdamW](experiments/02.89-ppu-clip-adamw/README.md) | [同状态单步更新](experiments/02.89-ppu-clip-adamw/scripts/adam.py) | [两次独立构建](experiments/02.89-ppu-clip-adamw/data/) | [融合本身节约约 31 μs](experiments/02.89-ppu-clip-adamw/reports/results.md) |
| [02.90 PPU AdamW 分段](experiments/02.90-ppu-clip-adamw-trace/README.md) | [归约、缩放、更新](experiments/02.90-ppu-clip-adamw-trace/scripts/trace.py) | [两次独立构建](experiments/02.90-ppu-clip-adamw-trace/data/) | [取消缩放后更新核多约 18 μs](experiments/02.90-ppu-clip-adamw-trace/reports/results.md) |
| [02.91 PPU AdamW 权重副本](experiments/02.91-ppu-adamw-weight-copy/README.md) | [融合与独立转换](experiments/02.91-ppu-adamw-weight-copy/scripts/weights.py) | [两次独立构建](experiments/02.91-ppu-adamw-weight-copy/data/) | [全链再快约 10%](experiments/02.91-ppu-adamw-weight-copy/reports/results.md) |
| [02.92 PPU 权重副本分段](experiments/02.92-ppu-adamw-weight-copy-trace/README.md) | [更新与副本](experiments/02.92-ppu-adamw-weight-copy-trace/scripts/trace.py) | [两次独立构建](experiments/02.92-ppu-adamw-weight-copy-trace/data/) | [更新多约 12 μs，省去约 48 μs 转换](experiments/02.92-ppu-adamw-weight-copy-trace/reports/results.md) |
| [02.93 PPU AdamW 多步精度](experiments/02.93-ppu-adamw-drift/README.md) | [双因素对照](experiments/02.93-ppu-adamw-drift/scripts/drift.py) | [两次独立构建](experiments/02.93-ppu-adamw-drift/data/) | [终点误差缩小 13.8～18.2 倍](experiments/02.93-ppu-adamw-drift/reports/results.md) |
| [02.94 PPU AdamW 序列追踪](experiments/02.94-ppu-adamw-drift-trace/README.md) | [128 步追踪](experiments/02.94-ppu-adamw-drift-trace/scripts/trace.py) | [两次独立构建](experiments/02.94-ppu-adamw-drift-trace/data/) | [自定义路径 15 组偏差超限](experiments/02.94-ppu-adamw-drift-trace/reports/results.md) |
| [02.95 PPU 偏差校正优化](experiments/02.95-ppu-adamw-coeff/README.md) | [合并与查表](experiments/02.95-ppu-adamw-coeff/scripts/sequence.py) | [两次独立构建](experiments/02.95-ppu-adamw-coeff/data/) | [保留精度且每步省约 3.37 μs](experiments/02.95-ppu-adamw-coeff/reports/results.md) |
| [02.96 PPU 校正合并追踪](experiments/02.96-ppu-adamw-coeff-trace/README.md) | [核序列](experiments/02.96-ppu-adamw-coeff-trace/scripts/trace.py) | [两次独立构建](experiments/02.96-ppu-adamw-coeff-trace/data/) | [每步从五次发射降到四次](experiments/02.96-ppu-adamw-coeff-trace/reports/results.md) |
| [02.97 PPU 大矩阵更新](experiments/02.97-ppu-adamw-large/README.md) | [校正路径对照](experiments/02.97-ppu-adamw-large/scripts/large.py) | [两次独立构建](experiments/02.97-ppu-adamw-large/data/) | [精度改善，速度差未过门槛](experiments/02.97-ppu-adamw-large/reports/results.md) |
| [02.98 PPU 大矩阵校正追踪](experiments/02.98-ppu-adamw-large-trace/README.md) | [核时间](experiments/02.98-ppu-adamw-large-trace/scripts/trace.py) | [两次独立构建](experiments/02.98-ppu-adamw-large-trace/data/) | [节约约 4 μs，占全链约 1%](experiments/02.98-ppu-adamw-large-trace/reports/results.md) |
| [02.99 PPU 线性回归闭环](experiments/02.99-ppu-adamw-train/README.md) | [256 步训练](experiments/02.99-ppu-adamw-train/scripts/train.py) | [两次独立构建](experiments/02.99-ppu-adamw-train/data/) | [留出 MSE 降到初始约 1%](experiments/02.99-ppu-adamw-train/reports/results.md) |
| [02.100 PPU 训练闭环追踪](experiments/02.100-ppu-adamw-train-trace/README.md) | [逐步核验](experiments/02.100-ppu-adamw-train-trace/scripts/trace.py) | [两次独立构建](experiments/02.100-ppu-adamw-train-trace/data/) | [每步两次 GEMM，合并后六个事件](experiments/02.100-ppu-adamw-train-trace/reports/results.md) |
| [02.101 PPU 训练基线复核](experiments/02.101-ppu-train-baselines/README.md) | [同窗双计时](experiments/02.101-ppu-train-baselines/scripts/baselines.py) | [两次独立构建](experiments/02.101-ppu-train-baselines/data/) | [最快框架后处理与合并路径相差 6.26 倍](experiments/02.101-ppu-train-baselines/reports/results.md) |
| [02.102 PPU 框架训练追踪](experiments/02.102-ppu-train-baselines-trace/README.md) | [逐步核序列](experiments/02.102-ppu-train-baselines-trace/scripts/trace.py) | [两次独立构建](experiments/02.102-ppu-train-baselines-trace/data/) | [相同 9 个事件，时间相差逾六倍](experiments/02.102-ppu-train-baselines-trace/reports/results.md) |
| [02.103 PPU 冻结梯度后处理](experiments/02.103-ppu-train-stages/README.md) | [同输入重放](experiments/02.103-ppu-train-stages/scripts/stage.py) | [两次独立构建](experiments/02.103-ppu-train-stages/data/) | [框架张量算式 108.08 μs，combo 11.61 μs](experiments/02.103-ppu-train-stages/reports/results.md) |
| [02.104 PPU 冻结梯度追踪](experiments/02.104-ppu-train-stages-trace/README.md) | [逐步复制检查](experiments/02.104-ppu-train-stages-trace/scripts/trace.py) | [两次独立构建](experiments/02.104-ppu-train-stages-trace/data/) | [4608 次恢复均为 512 KiB](experiments/02.104-ppu-train-stages-trace/reports/results.md) |
| [02.105 PPU 训练图重放](experiments/02.105-ppu-train-graph/README.md) | [非默认流捕获](experiments/02.105-ppu-train-graph/scripts/graph.py) | [两次独立构建](experiments/02.105-ppu-train-graph/data/) | [tensor 1.335×，combo 未过门槛](experiments/02.105-ppu-train-graph/reports/results.md) |
| [02.106 PPU 训练图追踪](experiments/02.106-ppu-train-graph-trace/README.md) | [逐步核验](experiments/02.106-ppu-train-graph-trace/scripts/trace.py) | [两次独立构建](experiments/02.106-ppu-train-graph-trace/data/) | [图重放后设备事件数不变](experiments/02.106-ppu-train-graph-trace/reports/results.md) |
| [02.107 PPU 前向残差](experiments/02.107-ppu-train-residual/README.md) | [逐步与图对照](experiments/02.107-ppu-train-residual/scripts/residual.py) | [两次独立构建](experiments/02.107-ppu-train-residual/data/) | [残差误差下降，速度未过门槛](experiments/02.107-ppu-train-residual/reports/results.md) |

新实验在对应课次下保存 scripts、data、reports 和复现说明。runs 仅用于暂存，正式数据脱敏后随脚本和报告提交。跨课分析放在 scripts，公式放在 src，官方参数和来源放在 specs。 可复用的结论、负结果和适用边界统一沉淀到 AiInfraKB，详见[实验与知识归档流程](AGENTS.md)。

## 离线复算

以下命令仅需要 Python 标准库。第二条从原始采样和规格快照生成对比报告。

```bash
python experiments/02-roofline/scripts/analyze_roofline.py
python scripts/compare_h200.py > experiments/02-roofline/reports/h200-comparison.md
python experiments/02.4-ppu-m890p/scripts/analyze.py
python experiments/02.4-ppu-m890p/scripts/plot.py
```
