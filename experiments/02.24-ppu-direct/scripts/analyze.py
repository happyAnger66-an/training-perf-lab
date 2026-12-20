"""Compare direct production, saved inputs and explicit device-side packing."""
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[1]
M = run_path(str(ROOT.parent/"02.22-ppu-producer/scripts/analyze.py"))
BASE, BUILDS, SEEDS, aggregate, SHAPES = (M[k] for k in ("BASE","BUILDS","SEEDS","aggregate","SHAPES"))
MODES = ("pack","early","g","stage_x","x","gx")
COMPARE = [("pack",mode) for mode in MODES[1:]]+[("early","stage_x"),("g","stage_x"),("x","gx")]


def traffic(shape,mode):
    """Bytes copied once, counting payload, not read+write traffic."""
    if mode not in MODES:
        raise ValueError(mode)
    t,h,o,_ = shape
    g = mode in ("pack","early","x")
    x = mode in ("pack","early","g","stage_x")
    return 4*(g+x), 8*t*(g*o+x*h)


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs = {}
    for name,seeds in zip(("measure","replicate"),BUILDS.values()):
        runs.update(M["parse"](data/name,seeds,MODES))
    for name in ("sdk.txt","compiler.txt","resources.csv"):
        assert (data/"measure"/name).read_bytes() == (data/"replicate"/name).read_bytes()
    events,comparison,gates = [],[],[]
    for sh in SHAPES:
        dims = dict(zip(("t","h","o","l"),sh))
        for tag, members in [*BUILDS.items(), ("both",BUILDS)]:
            for mode in MODES:
                runs[tag,sh,mode] = aggregate([runs[s,sh,mode] for s in members])
        for tag in (*SEEDS,*BUILDS,"both"):
            for mode in MODES:
                n,size = traffic(sh,mode)
                a = runs[tag,sh,mode]
                events.append(dict(**dims,tag=tag,mode=mode,g1=a[0],g2=a[1],g3=a[2],g4=a[3],
                                   done=a[4],tail=a[5],copies=n,copy_bytes=size,staging_bytes=size))
        row = dict(**dims)
        for mode in MODES:
            row[mode+"_us"] = runs["both",sh,mode][4]
        for ref,mode in COMPARE:
            def ratio(tag):
                return runs[tag,sh,ref][4]/runs[tag,sh,mode][4]
            r = ratio("both")
            label = BASE["gate"]([ratio(s) for s in BUILDS],[ratio(s) for s in SEEDS])
            gates.append(dict(**dims,baseline=ref,candidate=mode,build_a=ratio("a"),build_b=ratio("b"),
                              ratio=r,gate=label))
            if ref=="pack":
                row[mode+"_ratio"] = r
                row[mode+"_gate"] = label
        comparison.append(row)
    for name,rows in (("events",events),("comparison",comparison),("gates",gates)):
        BASE["write"](dest/(name+".csv"),rows)


if __name__ == "__main__":
    analyze(ROOT/"data",ROOT/"reports")
