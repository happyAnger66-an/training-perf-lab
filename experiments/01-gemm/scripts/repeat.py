"""Reconstructed five-round protocol for worker-gemm-clean.jsonl."""
import os
import subprocess
import sys
import gemm


def check(limit):
    index = os.environ["CUDA_VISIBLE_DEVICES"]
    if not index.isdecimal():
        raise ValueError("Select one GPU by physical index")
    ids = subprocess.check_output([
        "nvidia-smi", "-i", index, "--query-compute-apps=pid", "--format=csv,noheader"
    ], text=True).split()
    if len(ids) > limit:
        raise RuntimeError("Unexpected GPU process")


if __name__ == "__main__":
    check(0)
    gemm.torch.cuda.init()
    sizes = [64, 256, 1024, 4096]
    for i in range(5):
        for m in (sizes if i % 2 == 0 else reversed(sizes)):
            check(1)
            sys.argv = ["gemm.py", "--m", str(m), "--warmup", "500", "--repeat", "200"]
            gemm.main()
            check(1)
