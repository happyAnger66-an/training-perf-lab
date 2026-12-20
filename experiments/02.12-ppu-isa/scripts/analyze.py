"""Verify the archive and compare kernel loop regions, not entire binaries."""
import csv
import json
import re
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
COMMON = run_path(str(ROOT.parent/"02.7-ppu-tiling/scripts/analyze.py"))
CONFIGS = dict(s3=(3,2,1,0), s4=(4,3,2,0), p3=(3,2,1,0), p4=(4,3,2,0),
               wait1=(4,3,1,0), near=(4,2,1,0), roll3=(3,2,1,1),
               roll4=(4,3,2,1), mask4=(4,3,2,2), prev4=(4,3,2,3))


def parse_code(path):
    result = {}
    for section in re.split(r"^@", path.read_text(), flags=re.M)[1:]:
        name, *lines = section.splitlines()
        symbol = tuple(map(int, re.findall(r"Li([0-9]+)E", name)))
        assert symbol not in result
        result[symbol] = [re.sub(r"<BB[0-9]+_", "<BB_", line) for line in lines]
    return result


def inspect_loop(key, lines, keep):
    # This build uses an 8-byte PC stride and a signed 20-bit branch offset
    # relative to the following instruction. Reject unfamiliar control flow.
    end, = [i for i,line in enumerate(lines) if "s.cbr" in line and "<BB_2>" in line]
    back = int(lines[end].split()[-2], 16) - (1 << 20)
    assert -512 < back < -1
    loop = lines[end + 1 + back : end + 1]
    pcs = [int(line.split()[0], 16) for line in loop]
    assert pcs == list(range(pcs[0], pcs[-1]+8, 8)) and len(loop) == -back
    ops = [line.split()[1] for line in loop]
    assert ops[0] == "s.add.i32" and "s.cbr.nz" in ops[3:5]
    assert [s.split()[-1] for s in loop if "s.wait commit_group" in s] == [
        f"commit_group({keep})", "commit_group(0)"]
    assert ops.count("vmem.acp.commit.grp") == ops.count("s.blksyn.defer") == 1
    mma = [i for i, op in enumerate(ops) if op.startswith("v.mma.")]
    copies = sum(op.startswith("vmem.ld.tsm.") for op in ops)
    assert copies == 4 and len(mma) == 16 and ops.count("tsm.ld.b32") == 32
    return dict(case=key, pc_start=hex(pcs[0]), pc_end=hex(pcs[-1]), static=len(loop),
                copies=copies, mma=len(mma), before_first_mma=mma[0],
                tsm_loads=ops.count("tsm.ld.b32"),
                tsm_sreg_base=sum("tsm.ld.b32 " in line and "[sreg" in line for line in loop),
                v_madl=ops.count("v.madl.i32"), v_shll=ops.count("v.shll.b32"),
                s_add=ops.count("s.add.i32"), waits=sum("s.wait tsmcnt" in line for line in loop),
                keep=keep)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 8) if isinstance(v,float) else v for k,v in row.items()})


def analyze(data, dest, seeds=(42,43)):
    if not __debug__:
        raise RuntimeError("Run without -O")
    assert len(seeds)==2 and seeds[0]!=seeds[1]
    snapshots = ("before", "after", "pre-resource", "pre-trace", *(f"pre-{seed}" for seed in seeds))
    COMMON["verify"](data, "SHA256SUMS", {
        *(s+".csv" for s in snapshots), "sdk.txt", "compiler.txt", "resources.csv",
        "events.jsonl", *(f"run-{seed}.jsonl" for seed in seeds), "isa.txt",
    })
    for name in snapshots:
        with (data/(name+".csv")).open() as f:
            cards = list(csv.reader(f, skipinitialspace=True))
        assert len(cards)==8 and cards[7][:2] == ["7", "ZW-M890P"]
        assert int(cards[7][2]) < 1024 and float(cards[7][4]) == 950
    times = COMMON["parse_runs"](data, CONFIGS, seeds)
    events = [json.loads(line) for line in (data/"events.jsonl").read_text().splitlines()]
    assert len(events)==(1+len(CONFIGS))*10 and sum(e["case"]=="reg4" for e in events)==10
    with (data/"resources.csv").open() as f:
        attrs = list(csv.DictReader(f))
    assert [a["case"] for a in attrs] == list(CONFIGS)
    code = parse_code(data/"isa.txt")
    rows, loops = [], []
    for a in attrs:
        key = a["case"]
        params = tuple(int(a[k]) for k in ("slots","distance","keep","index"))
        assert params == CONFIGS[key]
        slots, distance, keep, index = params
        old = key in ("s3","s4")
        symbol = (slots,) if old else params
        func = ("ring" if old else "probe")+"<"+", ".join(map(str,symbol))+">"
        loops.append(inspect_loop(key, code[symbol], keep))
        regs, local, static, extra, blocks, threads, sms = (
            int(a[k]) for k in ("regs","local_B","static_B","extra_B","blocks",
                                "max_threads_sm","sm_count"))
        assert threads == 2048 and sms == 39 and blocks > 0
        assert static == slots*10496 and static+extra == 41984
        trace = [e for e in events if e["case"]==key]
        assert len(trace)==10
        for e in trace:
            assert func in e["kernel"] and e["grid"]==[32,32,1] and e["block"]==[128,1,1]
            assert e["regs"]==regs and e["shared"]==static+extra
            assert isfinite(e["us"]) and e["us"]>0
        ms = median(times[key])
        rows.append(dict(case=key, **{f"ms{seed}":t for seed,t in zip(seeds,times[key])}, ms=ms,
                         tflops=2*4096**3/(ms*1e9), vs_p4=median(times["p4"])/ms,
                         trace_ms=median(e["us"] for e in trace)/1000, regs=regs,
                         local_B=local, total_B=static+extra, blocks=blocks))
    # Compare the disassembled instruction text after normalizing basic block IDs.
    original = code[4,3,2,0]
    assert original == code[4,] == code[4,3,2,2]
    assert [l.replace("commit_group(2)", "commit_group(1)") for l in original] == code[4,3,1,0]
    write(dest/"summary.csv",rows)
    write(dest/"loop.csv",loops)


if __name__ == "__main__":
    analyze(ROOT/"data", ROOT/"reports")
    analyze(ROOT/"data-repeat", ROOT/"reports/repeat", (142,143))
    assert (ROOT/"data/isa.txt").read_bytes() == (ROOT/"data-repeat/isa.txt").read_bytes()
