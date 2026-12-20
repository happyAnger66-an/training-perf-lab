# 02.36 · 最后一次乘法直接转换输出格式

[02.34](../02.34-ppu-cast/reports/results.md) 测得单独转换仍有近 87 μs 成本。本节验证能否在最后一次库调用中以 FP32 读入已有梯度，再把结果写入独立 BF16 缓冲。这里单测末次更新，未运行前面三个微批。

[计划](plan.md) · [Lt 调用与完整校验](scripts/bench.cu) · [结果](reports/results.md)

在本目录执行 `python3 -B scripts/analyze.py`，需要 Python 3.10+ 标准库与 02.22 的分析依赖。复测时保留 02.3、02.5、02.17、02.18 的环境和头文件，在原分配的 ZW-M890P 卡 7 空闲时运行。使用新的归档目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```

额外依赖 PPU 兼容层的 cublasLt.h 和 libcublasLt。复测时在对应 SDK 的 CUDA_SDK/include/cublas_api.h 内核对状态码定义。
