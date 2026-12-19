"""Decimal TB/s times FLOP/byte gives decimal TFLOP/s."""


def estimate(m, k, n, bandwidth, compute, element_bytes=2):
    if min(m, k, n, bandwidth, compute, element_bytes) <= 0:
        raise ValueError("dimensions and rates must be positive")
    work = 2 * m * n * k
    traffic = element_bytes * (m * k + k * n + m * n)
    intensity = work / traffic
    rate = min(compute, bandwidth * intensity)
    return intensity, rate, work / (rate * 1e6)  # FLOP/B, TFLOP/s, microseconds
