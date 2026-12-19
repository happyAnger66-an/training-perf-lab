"""Dense GEMM metrics. One fused multiply-add counts as two FLOPs."""
from math import ceil
from statistics import median


def summarize(m, n, k, element_bytes, samples_ms):
    times = sorted(samples_ms)
    if not times or min(m, n, k, element_bytes, times[0]) <= 0:
        raise ValueError("dimensions, element size and timings must be positive")
    flops = 2 * m * n * k
    ideal_bytes = element_bytes * (m * k + k * n + m * n)
    return {
        "median_ms": median(times),
        "p90_ms": times[ceil(0.9 * len(times)) - 1],
        "tflops": flops / (median(times) * 1e9),
        "ideal_flops_per_byte": flops / ideal_bytes,
    }
