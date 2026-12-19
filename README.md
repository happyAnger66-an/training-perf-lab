# Training Performance Lab

用 H200 和 PPU 学习分布式训练性能建模。每一课先写下预测，再运行实验，最后用测量结果解释误差。

主线阅读为 Animesh Jain 的 [What Is the Fastest Way to Train Kimi K3 on 512 GB300s?](https://anijain2305.github.io/posts/kimi-k3-roofline/)。原文的 GB300 数据用于理解方法，各设备的性能参数以本地实测为准。

## 第一次运行

在仓库根目录执行。使用 Python 3.10+ 和与设备驱动匹配的 PyTorch。PPU 的型号和软件栈待确认，目前仅提供 CUDA 和 CPU 路径。

```bash
# 无加速卡也能检查计算公式和输出格式
python -m unittest discover -s tests -v
python scripts/gemm.py --device cpu --dtype float32 --m 32 --n 64 --k 128 --repeat 3

# 在空闲的 H200 上运行第一课
bash experiments/01-gemm/run.sh
```

[第一课实验说明](experiments/01-gemm/README.md) · [学习路线](docs/roadmap.md) · [实验记录模板](reports/template.md)

## 如何记录

- 在 `docs/` 写推导和阅读笔记，在 `experiments/编号-主题/` 保存实验说明和运行入口。
- 将可复用的模型放入 `src/`，命令行工具放入 `scripts/`，测试放入 `tests/`。
- 原始数据写入已忽略的 `runs/`。复制模板到 `reports/日期-设备-主题.md`，提交环境版本、命令、关键结果和结论。需要复核时附上脱敏后的 JSONL。
- 提交前检查差异，避免写入内部地址、凭据、模型权重和大型性能跟踪文件。

[第二课 · HBM 与 Roofline](experiments/02-roofline/README.md) · [Worker 实测报告](reports/worker-roofline.md)
