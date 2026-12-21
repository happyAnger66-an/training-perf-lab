"""Compare prepacked and file-backed inputs while replaying the exact 02.309 graphs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter_ns as now

import torch
from torch.utils.data import Dataset, DataLoader

GROUPS, ROWS = 96, 4320
ELEMENTS = ROWS * 768
MODES = ("ready", "page0", "pin0", "direct0", "page2", "pin2")


def pack(rows, pinned=False):
    # The graph expects a single flat [X | Y] buffer, not interleaved columns.
    out = torch.empty(rows.numel(), dtype=rows.dtype, pin_memory=pinned)
    x, y = out.split([rows.shape[0]*512, rows.shape[0]*256])
    x.view(-1, 512).copy_(rows[:, :512])
    y.view(-1, 256).copy_(rows[:, 512:])
    return out


class Samples(Dataset):
    def __init__(self, path, direct=False):
        self.path, self.direct, self.data = str(path), direct, None

    def __len__(self):
        return GROUPS

    def __getitem__(self, i):
        start = now()
        if self.data is None:
            self.data = torch.from_file(self.path, size=GROUPS*ELEMENTS,
                                        dtype=torch.bfloat16).view(GROUPS, ROWS, 768)
        item = pack(self.data[i], self.direct)
        return i, item, now()-start


def loader(mode, path, inputs):
    if mode == "ready":
        return [(i, v, 0) for i, v in enumerate(inputs)]
    workers = int(mode[-1])
    kwargs = dict(prefetch_factor=2, multiprocessing_context="spawn",
                  persistent_workers=True, timeout=45) if workers else {}
    return DataLoader(Samples(path, mode == "direct0"), batch_size=None,
                      num_workers=workers, pin_memory=mode.startswith("pin"), **kwargs)


def event():
    return torch.cuda.Event(enable_timing=True)


def run(seq, source, mode, dual, trace, reference):
    seq.reset()
    graph = seq.graphs["lt"]
    main = torch.cuda.current_stream()
    transfer = graph.aux if dual else main
    # Bound the live CPU inputs. Never allow reuse before DMA has finished.
    inflight = [None, None]
    marks = [[event() for _ in range(4)] for _ in range(GROUPS)] if trace else []
    expected_pin = not mode.startswith("page")
    samples = []
    anchor = event()
    torch.cuda.synchronize()
    start = now()
    anchor.record(main)
    if dual:
        transfer.wait_event(anchor)
    it = iter(source)
    init_ns = now()-start
    for i in range(GROUPS):
        k = i % 2
        t = now()
        j, host, packed = next(it)
        wait_ns = now()-t
        assert j == i and host.is_pinned() == expected_pin
        if i >= 2:
            # Host buffers are immutable and PyTorch-owned. Keep an explicit
            # reference through the transfer even with a custom pinned allocator.
            graph.ready[k].synchronize()
            if dual:
                transfer.wait_event(graph.free[k])
        inflight[k] = host
        with torch.cuda.stream(transfer):
            if trace:
                marks[i][0].record()
            seq.stages[k].copy_(host, non_blocking=True)
            if trace:
                marks[i][1].record()
            graph.ready[k].record()
        if dual:
            main.wait_event(graph.ready[k])
        if trace:
            marks[i][2].record()
        graph.graphs[k].replay()
        if trace:
            marks[i][3].record()
        graph.free[k].record(main)
        samples.append([wait_ns, packed])
    torch.cuda.synchronize()
    elapsed = now()-start
    assert int(seq.step.item()) == GROUPS*8
    for x, y in zip((*seq.states, seq.d, seq.low, seq.dx), reference, strict=True):
        assert torch.equal(x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8))
    return dict(mode=mode, dual=dual, wall_ns=elapsed, init_ns=init_ns, samples=samples,
                pinned=expected_pin, byte_diff=0, steps=int(seq.step.item()),
                marks_us=[[anchor.elapsed_time(v)*1000 for v in row] for row in marks])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int)
    args = p.parse_args()
    torch.set_num_threads(2)
    base = Path(__file__).resolve().parents[2] / "02.309-ppu-train-relu-host-309/scripts"
    sys.path.insert(0, str(base))
    import variants as old
    old.MEASURE_START = True
    seq = old.Sequence(old.init(args.out), args.seed, "t540_3")
    checks = seq.validate()["lt"]
    assert len(checks) == 10
    ref = seq.first_state
    rng = random.Random(args.seed)
    modes = rng.sample(MODES, len(MODES))
    header = dict(seed=args.seed, torch=torch.__version__, cpu_count=len(os.sched_getaffinity(0)),
                  device=torch.cuda.get_device_name(), checks=checks, modes=modes)
    with tempfile.NamedTemporaryFile(dir=args.out, suffix=".bf16") as f:
        digest = hashlib.sha256()
        for buf in seq.host:
            x, y = buf.split([ROWS*512, ROWS*256])
            rows = torch.cat((x.view(ROWS, 512), y.view(ROWS, 256)), dim=1)
            data = rows.view(torch.uint8).numpy().tobytes()
            digest.update(data)
            f.write(data)
        f.flush()
        os.fsync(f.fileno())
        assert f.tell() == GROUPS*ELEMENTS*2
        header.update(input_sha256=digest.hexdigest(), file_bytes=f.tell())
        with (args.out/"loader.jsonl").open("x") as log:
            print(json.dumps(header), file=log, flush=True)
            for mode in modes:
                source = loader(mode, f.name, seq.host)
                for r in range(7):
                    for dual in rng.sample([True, False], 2):
                        row = run(seq, source, mode, dual, r == 6, ref)
                        row.update(round=r)
                        print(json.dumps(row), file=log, flush=True)
                del source
                print("completed", mode, flush=True)
    seq.audit_inputs()


if __name__ == "__main__":
    main()
