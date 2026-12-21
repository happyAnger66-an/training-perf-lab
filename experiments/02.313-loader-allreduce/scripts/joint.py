"""Full rank-local input path plus per-step data-parallel gradient updates."""
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from datetime import timedelta
from time import perf_counter_ns as now

import torch
import torch.distributed as dist

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE/"02.311-loader/scripts"))
sys.path.insert(0, str(BASE/"02.312-gradient-overlap/scripts"))
import loader
from overlap import Step, capture

GROUPS, ROWS = 96, 4096
loader.ROWS, loader.ELEMENTS = ROWS, ROWS*768
POLICIES = ("flat", "late", "early")


class Pipeline:
    def __init__(self, seed, rank, buffers):
        self.model = m = Step(seed, 512, rank)
        self.stages = [x.cuda() for x in buffers[:2]]
        self.ops = []
        for stage in self.stages:
            x, y = stage.split([ROWS*512, ROWS*256])
            pairs = []
            for m.x, m.y in zip(x.view(8, 512, 512), y.view(8, 512, 256)):
                # Captured addresses point into stage. The same weights and
                # gradient buffers are used sequentially by every graph.
                pairs.append((capture(m.forward_dw2), capture(m.backward_dw1)))
            self.ops.append(pairs)
        self.transfer = torch.cuda.Stream()
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.free = [torch.cuda.Event() for _ in range(2)]
        m.reset()

    def run(self, data, policy, dual, count=GROUPS):
        m = self.model
        main = torch.cuda.current_stream()
        tx = self.transfer if dual else main
        m.reset()
        dist.barrier()
        torch.cuda.synchronize()
        profile = count == 8
        if profile:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA])
            prof.start()
        retained = [None, None]
        waits = []
        start = now()
        it = iter(data)
        if dual:
            tx.wait_stream(main)
        for i in range(count):
            k = i % 2
            t = now()
            j, src, _ = next(it)
            waits.append(now()-t)
            assert j == i and src.is_pinned()
            if i >= 2:
                self.ready[k].synchronize()
                if dual:
                    tx.wait_event(self.free[k])
            retained[k] = src
            with torch.cuda.stream(tx):
                self.stages[k].copy_(src, non_blocking=True)
                self.ready[k].record()
            if dual:
                main.wait_event(self.ready[k])
            for m.top, m.bottom in self.ops[k]:
                m.step(policy)
            self.free[k].record()
        torch.cuda.synchronize()
        stats = dict(wall_us=(now()-start)/1000/(count*8), waits_ns=waits)
        if profile:
            prof.stop()
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"events.json"
                prof.export_chrome_trace(str(path))
                events = sorted((e for e in json.loads(path.read_text())["traceEvents"]
                                 if e.get("cat") in ("kernel","gpu_memcpy") and e["dur"] > 0),
                                key=lambda e: e["ts"])
            timeline, lanes = [], {}
            for e in events:
                if e["cat"] == "gpu_memcpy":
                    if e["args"].get("bytes") != ROWS*768*2:
                        continue
                    kind = "upload"
                else:
                    kind = "reduce" if "allreduce" in e["name"].lower() else "compute"
                key = e["args"].get("stream", e["tid"])
                timeline.append([kind, lanes.setdefault(key, len(lanes)),
                                 round(e["ts"]-events[0]["ts"], 4), e["dur"]])
            stats["events"] = timeline
        return stats


def main(out, seed):
    rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(2)
    assert int(os.environ["WORLD_SIZE"]) == 2 and torch.cuda.device_count() == 2
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        rng = random.Random(seed)
        gen = torch.Generator().manual_seed(seed*100+rank)
        with tempfile.NamedTemporaryFile(dir=out, suffix=".bf16") as f:
            packed = []
            for i in range(GROUPS):
                # Build the reference from the original fields, without reading the file.
                x, y = (torch.randn(ROWS, n, generator=gen).bfloat16() for n in (512, 256))
                packed.append((i, torch.cat([x.flatten(), y.flatten()]).pin_memory(), 0))
                f.write(torch.cat([x, y], dim=1).view(torch.uint8).numpy().tobytes())
            f.flush()
            os.fsync(f.fileno())
            assert f.tell() == 603979776
            data = loader.loader("direct0", f.name, None)
            pipe = Pipeline(seed, rank, [v[1] for v in packed[:2]])
            pipe.run(packed, "flat", False)
            baseline = pipe.model.w.clone()
            assert torch.isfinite(baseline).all() and not torch.equal(baseline, pipe.model.initial)
            states = [torch.empty_like(baseline) for _ in range(2)]
            dist.all_gather(states, baseline)
            assert torch.equal(*states)
            short = None
            cases = [(policy, dual) for policy in POLICIES for dual in (False, True)]
            with (out/f"rank-{rank}.jsonl").open("x") as log:
                for r in range(7):
                    for policy, dual in rng.sample(cases, len(cases)):
                        steps = 64 if r == 6 else 768
                        stats = pipe.run(data, policy, dual, steps//8)
                        if r != 6:
                            assert torch.equal(pipe.model.w, baseline)
                        else:
                            if short is None:
                                short = pipe.model.w.clone()
                            assert torch.equal(pipe.model.w, short)
                        row = dict(rank=rank, seed=seed, mode=policy, dual=dual,
                                   steps=steps, round=r, byte_diff=0, **stats)
                        print(json.dumps(row), file=log, flush=True)
                    print("round", rank, r, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
