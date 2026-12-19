"""Print a reproducible Markdown comparison using archived CUDA event samples."""
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.units import seconds_for_flops

spec = json.loads((ROOT / "specs/h200.json").read_text())
models = spec["models"]
data = ROOT / "experiments/02-roofline/data"


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


main = read(data / "worker-roofline.jsonl")
cross = read(data / "worker-warmup.jsonl")
first = read(ROOT / "experiments/01-gemm/data/worker-gemm-clean.jsonl")


def rate(rows, work, count):
    if len(rows) != 5:
        raise ValueError("Expected five rounds")
    values = []
    for r in rows:
        times = r["samples_ms"]
        if len(times) != count or min(times) <= 0:
            raise ValueError("Invalid samples")
        values.append(work / (median(times) * 1e9))
    return median(values)


def gemm(rows, m, count):
    return rate([r for r in rows if (r["m"], r["k"], r["n"], r["dtype"]) ==
                 (m, 4096, 4096, "bfloat16")], 2*m*4096**2, count)


def dense(model):
    return model["sparse_bf16_tflops"] / spec["sparse_multiplier"]


print(f"""# H200 官方规格与单卡实测

[官方规格]({spec['source']}) · [结构化稀疏说明]({spec['sparsity_source']}) · [参数快照](../../../specs/h200.json)

设备具体版本未确认，以下并列两种参照。官方 BF16 栏含 2:4 稀疏加速，按理论倍率 {spec['sparse_multiplier']} 折算稠密峰值，受官网舍入影响。带宽无需折半。
""")
for name, model in models.items():
    print(f"- {name} 的 BF16 稠密参考值为 {model['sparse_bf16_tflops']} ÷ {spec['sparse_multiplier']} = {dense(model)} TFLOP/s，带宽为 {model['bandwidth_TB_s']} TB/s。")
print("""
## 从采样到达成率

每轮取 CUDA Event 耗时中位数 t（ms），先算每轮吞吐，再取五轮中位数。复制的读写字节数为 2 × MiB × 2²⁰，GEMM 的运算量为 2MNK。两者均除以 t × 10⁹，分别得到 TB/s 和 TFLOP/s。复制结果代表有效带宽。达成率 = 实测 ÷ 对应峰值，差距 = 1 − 达成率。

| 测项 | 实测 | SXM 达成率 / 差距 | NVL 达成率 / 差距 |
|---|---:|---:|---:|""")


def line(title, value, copy=False):
    cells = []
    for model in models.values():
        ratio = value / (model["bandwidth_TB_s"] if copy else dense(model))
        cells.append(f"{ratio:.1%} / {1-ratio:.1%}")
    print(f"| {title} | {value:.3f} | " + " | ".join(cells) + " |")


for m in [64, 256, 1024, 4096]:
    line(f"第一课 M={m}（TFLOP/s）", gemm(first, m, 200))
for case in ["copy", "compute", "reuse", "rotate"]:
    for size in sorted({r["size"] for r in main if r["case"] == case}):
        group = [r for r in main if r["case"] == case and r["size"] == size]
        work = 2 * size * (2**20 if case == "copy" else (8192 if case == "compute" else 4096)**2)
        value = rate(group, work, 100)
        title = {"copy": f"复制 {size} MiB（TB/s）", "compute": "8192³",
                 "reuse": f"复用 M={size}", "rotate": f"轮换 M={size}"}[case]
        line(title if case == "copy" else title + "（TFLOP/s）", value, case == "copy")

rates = {}
for warm, count in [(64, 100), (500, 200)]:
    rates[warm] = gemm([r for r in cross if r["warmup"] == warm], 4096, count)
    line(f"对照预热 {warm} 次（TFLOP/s）", rates[warm])
print("""
## 1 PFLOP 需要多久？

FLOP 是计算量，FLOP/s 是每秒吞吐。1 PFLOP = 10¹⁵ FLOP = 1000 TFLOP。若能持续以 R TFLOP/s 执行，则耗时为 1000/R 秒。若计算量缩为 1 TFLOP，则耗时为 1/R 秒，即 1000/R 毫秒。

| 吞吐参照 | TFLOP/s | 1 PFLOP（秒） | 1 TFLOP（毫秒） |
|---|---:|---:|---:|""")
for name, value in [(n, dense(v)) for n, v in models.items()] + [
    ("第二课轮换 4096³", rate([r for r in main if r["case"] == "rotate" and r["size"] == 4096], 2*4096**3, 100)),
    ("对照短预热", rates[64]), ("对照长预热", rates[500])]:
    print(f"| {name} | {value:.3f} | {seconds_for_flops(10**15, value):.4f} | {seconds_for_flops(10**12, value)*1000:.4f} |")
print("""
原示例混用了轮换权重与预热对照两组结果。比较预热设置请看最后两行。两组采样长度也不同，[对照分析](worker-roofline.md) 另给出相同的前 100 次统计。以上时间均为固定吞吐的外推，未直接运行 1 PFLOP。

[第一课数据](../../01-gemm/data/worker-gemm-clean.jsonl) · [主实验](../data/worker-roofline.jsonl) · [预热对照](../data/worker-warmup.jsonl) · [生成脚本](../../../scripts/compare_h200.py)""")
