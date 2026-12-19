def seconds_for_flops(flops, tflops):
    """Convert a FLOP count and a decimal TFLOP/s rate to seconds."""
    if flops < 0 or tflops <= 0:
        raise ValueError("Invalid work or throughput")
    return flops / (tflops * 10**12)
