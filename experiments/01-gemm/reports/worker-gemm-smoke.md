# 第一课 · 双节点环境中的单卡试跑

在 worker GPU 7 上使用提交 `3fca2cf` 的脚本。master 仅作 SSH 跳转和状态检查，两个节点的已有进程保持原样。用户标注 H200，驱动报告 L20X，PyTorch 实测 capability 为 (9, 0)。PyTorch 2.14.1+cu130，BF16，K=N=4096，每组预热 10 次，CUDA Event 采样 50 次。

| M | 启动前 GPU 利用率 | 中位数 μs | P90 μs | TFLOP/s |
|---:|---:|---:|---:|---:|
| 64 | 94% | 20.544 | 24.576 | 104.5 |
| 256 | 91% | 25.312 | 27.712 | 339.4 |
| 1024 | 94% | 53.632 | 56.480 | 640.7 |
| 4096 | 94% | 196.224 | 204.000 | 700.4 |

[逐次测量](../data/worker-gemm-smoke.jsonl)。初查时利用率为 0%，执行前已升高，且 SGLang 和 mock_gpu.py 均在运行。单次快照无法确定采样窗口内的竞争程度。此次只验证执行与数据采集流程，不用于校准性能模型。

在已确认空闲的 worker 上，从仓库根目录复现单组测量可使用 `CUDA_VISIBLE_DEVICES=7 /opt/sglang/bin/python experiments/01-gemm/scripts/gemm.py --device cuda --m 64`，依次替换 M。正式测量需记录整个采样窗口的后台负载。
