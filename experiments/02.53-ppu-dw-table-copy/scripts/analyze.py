"""Compare variants of only the indirect scaled copy on identical gradient buffers."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.51-ppu-dw-global-clip/scripts/analyze.py"))
MODES=("table","args","u1","u2","u4")


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={}
    for folder,seeds in zip(("measure","replicate"),M["BUILDS"].values()):
        runs.update(M["parse"](data/folder,seeds,MODES))
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    raw,summary=[],[]
    for p in M["PARTS"]:
        for full in (False,True):
            def get(tag,m):
                return runs[tag,p,m,full]
            for tag,members in [*M["BUILDS"].items(),("both",M["BUILDS"])]:
                for m in MODES:
                    values=[get(s,m) for s in members]
                    runs[tag,p,m,full]=tuple(fn(v[i] for v in values)
                                             for i,fn in enumerate((M["median"],max,M["median"],sum)))
            for tag in (*M["SEEDS"],*M["BUILDS"],"both"):
                row=dict(p=p,stage="full" if full else "post",tag=tag)
                row.update({m+"_us":get(tag,m)[0] for m in MODES})
                row["worst_error"]=max(get(tag,m)[1] for m in MODES)
                row["changed"]=sum(get(tag,m)[3] for m in MODES)
                for m in MODES[1:]:
                    def ratio(s):
                        return get(s,"table")[0]/get(s,m)[0]
                    row[m+"_speed"]=ratio(tag)
                    if tag=="both":
                        row[m+"_gate"]=M["BASE"]["gate"]([ratio(s) for s in M["BUILDS"]],
                                                         [ratio(s) for s in M["SEEDS"]])
                (summary if tag=="both" else raw).append(row)
    M["write"](dest/"runs.csv",raw)
    M["write"](dest/"comparison.csv",summary)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
