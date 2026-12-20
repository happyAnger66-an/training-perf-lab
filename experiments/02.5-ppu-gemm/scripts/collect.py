"""Run the 01, 02 warmup crossover and 02.2 event protocols on a PPU."""

import contextlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

EXP = Path(__file__).resolve().parents[2]


def lesson(path):
    spec = importlib.util.spec_from_file_location("lesson", EXP / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


idle = lesson("02.4-ppu-m890p/scripts/roofline.py").idle_check
gemm = lesson("01-gemm/scripts/gemm.py")
prepare = lesson("02.2-ncu/scripts/gemm.py").prepare


def run_protocol(path, cases):
    with path.open("x") as out:
        for m, warmup, count in cases:
            idle(1)
            sys.argv = [
                "gemm.py",
                "--m",
                str(m),
                "--warmup",
                str(warmup),
                "--repeat",
                str(count),
            ]
            with contextlib.redirect_stdout(out):
                gemm.main()
            idle(1)


def timing(path):
    sizes = [1, 8, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    with path.open("x") as out:
        for r in range(5):
            for m in sizes[2 * r :] + sizes[: 2 * r]:
                step = prepare(m)
                idle(1)
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                samples = []
                for _ in range(100):
                    start.record()
                    step()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end) * 1000)
                idle(1)
                print(
                    json.dumps(dict(m=m, round=r + 1, samples_us=samples)),
                    file=out,
                    flush=True,
                )


if __name__ == "__main__":
    data = Path(sys.argv[1])
    idle(0)
    sizes = [64, 256, 1024, 4096]
    protocols = [(64, 100), (500, 200)]
    run_protocol(
        data / "long.jsonl",
        [(m, 500, 200) for r in range(5) for m in sizes[:: 1 if r % 2 == 0 else -1]],
    )
    run_protocol(
        data / "warmup.jsonl",
        [
            (4096, w, c)
            for r in range(5)
            for w, c in protocols[:: 1 if r % 2 == 0 else -1]
        ],
    )
    timing(data / "timing.jsonl")
