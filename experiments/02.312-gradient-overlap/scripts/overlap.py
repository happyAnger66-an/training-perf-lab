"""Compare two-rank gradient release orders with identical training and input data."""
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter_ns

import torch
import torch.distributed as dist

POLICIES = ("flat", "late", "wait", "early")
STEPS = 64
SHAPES = (128, 512, 2048)


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    torch.cuda.synchronize()
    return graph


class Step:
    def __init__(self, seed, rows, rank):
        gen = torch.Generator().manual_seed(seed)
        self.initial = (torch.randn(768, 512, generator=gen)*.02).cuda()
        self.w = self.initial.clone()
        self.w1, self.w2 = self.w.split((512, 256))
        self.grad = torch.empty_like(self.w)
        self.d1, self.d2 = self.grad.split((512, 256))
        # Two distinct shards repeated to isolate communication from input stalls.
        self.xs, self.ys = [torch.randn(2, rows, n, generator=gen).bfloat16().cuda()
                            for n in (512, 256)]
        self.x, self.y = self.xs[rank], self.ys[rank]
        self.z = torch.empty_like(self.x)
        self.g = torch.empty_like(self.y)
        self.top = capture(self.forward_dw2)
        self.bottom = capture(self.backward_dw1)
        self.update = capture(self.optimize)
        self.reset()

    def reset(self):
        self.w.copy_(self.initial)

    def forward_dw2(self):
        torch.mm(self.x, self.w1.bfloat16().T, out=self.z)
        self.z.relu_()
        torch.mm(self.z, self.w2.bfloat16().T, out=self.g)
        self.g.sub_(self.y)
        torch.mm(self.g.T.float(), self.z.float(), out=self.d2)

    def backward_dw1(self):
        dz = (self.g @ self.w2.bfloat16()).masked_fill_(self.z <= 0, 0)
        torch.mm(dz.T.float(), self.x.float(), out=self.d1)

    def optimize(self):
        self.grad.mul_(.5)
        scale = (8192. / (torch.linalg.vector_norm(self.grad) + 1.e-6)).clamp_max_(1.)
        self.w.add_(self.grad * scale, alpha=-.00001)

    def step(self, policy):
        self.top.replay()
        if policy in ("early", "wait"):
            upper = dist.all_reduce(self.d2, async_op=True)
            if policy == "wait":
                upper.wait()
        self.bottom.replay()  # uses g, w2, z and x, never d2
        if policy == "flat":
            dist.all_reduce(self.grad)
        else:
            if policy == "late":
                upper = dist.all_reduce(self.d2, async_op=True)
            lower = dist.all_reduce(self.d1, async_op=True)
            if policy != "wait":
                upper.wait()
            lower.wait()
        self.update.replay()

    def oracle(self):
        # No collective or bucket scheduling. Evaluate both rank shards, then
        # independently sum the two weight gradients in FP64 on the host.
        ref = torch.zeros_like(self.initial, device="cpu", dtype=torch.float64)
        self.reset()
        for x, y in zip(self.xs, self.ys):
            z = (x @ self.w1.bfloat16().T).relu()
            g = (z @ self.w2.bfloat16().T) - y
            dz = (g @ self.w2.bfloat16()).masked_fill_(z <= 0, 0)
            ref[:512].addmm_(dz.cpu().double().T, x.cpu().double(), alpha=.5)
            ref[512:].addmm_(g.cpu().double().T, z.cpu().double(), alpha=.5)
        return ref

    def check(self, ref):
        self.reset()
        self.step("flat")
        error = float(torch.linalg.vector_norm(self.grad.cpu().double()-ref)
                      / torch.linalg.vector_norm(ref))
        target = self.initial.cpu().double() - 1.e-5 * ref * min(
            1., 8192./(float(torch.linalg.vector_norm(ref))+1.e-6))
        delta = float((self.w.cpu().double()-target).abs().max())
        assert error < 1.e-4 and delta < 1.e-5, (error, delta)
        self.reset()
        for _ in range(STEPS):
            self.step("flat")
        baseline = self.w.clone()
        assert torch.isfinite(baseline).all() and not torch.equal(baseline, self.initial)
        pair = [torch.empty_like(baseline) for _ in range(2)]
        dist.all_gather(pair, baseline)
        assert torch.equal(*pair)
        return baseline, error, delta


def window(model, policy, count, baseline):
    model.reset()
    for _ in range(8):
        model.step(policy)
    model.reset()
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    dist.barrier()
    torch.cuda.synchronize()
    start = perf_counter_ns()
    a.record()
    for _ in range(count):
        model.step(policy)
    b.record()
    torch.cuda.synchronize()
    wall = (perf_counter_ns()-start)/1000/count
    assert torch.equal(model.w, baseline)
    return wall, a.elapsed_time(b)*1000/count


def profile(model, policy, count):
    model.reset()
    dist.barrier()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(count):
            model.step(policy)
        torch.cuda.synchronize()
    # Only retain relative device timestamps, stream numbers and kernel labels.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"timeline.json"
        prof.export_chrome_trace(str(path))
        kernels = [e for e in json.loads(path.read_text())["traceEvents"]
                   if e.get("cat") == "kernel" and e["dur"] > 0]
    kernels.sort(key=lambda e: e["ts"])
    assert kernels
    labels, lanes, events = {}, {}, []
    for e in kernels:
        key = e["args"].get("stream", e["tid"])
        lane = lanes.setdefault(key, len(lanes))
        label = labels.setdefault(e["name"], len(labels))
        events.append([label, lane, round(e["ts"]-kernels[0]["ts"], 4), e["dur"]])
    return dict(labels=list(labels), events=events)


def main():
    out, seed = Path(sys.argv[1]), int(sys.argv[2])
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 2 and torch.cuda.device_count() == 2
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=60))
    try:
        rng = random.Random(seed)
        with (out/f"rank-{rank}.jsonl").open("x") as f:
            for rows in SHAPES:
                model = Step(seed, rows, rank)
                baseline, error, delta = model.check(model.oracle())
                params = dict(seed=seed, rank=rank, rows=rows, steps=STEPS,
                              grad_rel=error, weight_max_abs=delta, byte_diff=0)
                for r in range(5):
                    for mode in rng.sample(POLICIES, len(POLICIES)):
                        wall, device = window(model, mode, STEPS, baseline)
                        print(json.dumps(dict(**params, mode=mode, round=r,
                                              wall_us=wall, device_us=device)), file=f, flush=True)
                for mode in POLICIES:
                    trace = profile(model, mode, STEPS)
                    assert torch.equal(model.w, baseline)
                    print(json.dumps(dict(**params, mode=mode, round=5, **trace)), file=f, flush=True)
                print("done", rank, rows, flush=True)
                del model
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
