"""A no-overlap baseline for a BF16 GEMM followed by one optional collective."""

import argparse
import json
from bisect import bisect_left
from pathlib import Path


def latency(sizes, times, payload):
    if not sizes[0] <= payload <= sizes[-1]:
        raise ValueError("Payload outside measured range")
    j = bisect_left(sizes, payload)
    if sizes[j] == payload:
        return times[j]
    weight = (payload - sizes[j - 1]) / (sizes[j] - sizes[j - 1])
    return times[j - 1] + weight * (times[j] - times[j - 1])


def estimate(model, m, n, k, op=None, world=8):
    if min(m, n, k) <= 0:
        raise ValueError("Dimensions must be positive")
    rates = model["single"]
    ops = 2 * m * n * k
    logical = 2 * (m * k + k * n + m * n)
    compute = ops / rates["bf16_TFLOPs"] / 1e6
    memory = logical / rates["copy_TBps"] / 1e6
    payload = 2 * m * n / 2**20
    comm = 0
    if op:
        if op == "all_to_all" and (m * n) % world:
            raise ValueError("Output must split evenly across ranks")
        if op == "all_gather":
            payload *= world
        comm = latency(
            model["payload_MiB"], model["collective_us"][str(world)][op], payload
        )
    empirical = rates["fixed_weight_us"].get(f"{m}x{n}x{k}")
    return dict(
        fixed_weight_us=empirical,
        calibrated_serial_us=empirical + comm if empirical is not None else None,
        flop_per_byte=ops / logical,
        math_us=compute,
        copy_us=memory,
        roofline_us=max(compute, memory),
        payload_MiB=payload if op else 0,
        communication_us=comm,
        serial_us=max(compute, memory) + comm,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for dim in ("m", "n", "k"):
        parser.add_argument("--" + dim, type=int, default=4096)
    parser.add_argument("--world", type=int, choices=(8, 32), default=8)
    parser.add_argument("--op", choices=("all_reduce", "all_gather", "all_to_all"))
    model = json.loads(
        (Path(__file__).resolve().parents[1] / "reports/model.json").read_text()
    )
    print(json.dumps(estimate(model, **vars(parser.parse_args())), indent=2))
