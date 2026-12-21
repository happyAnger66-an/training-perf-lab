"""Recompute 8-device strategy comparisons from checked rank windows."""
from pathlib import Path
from runpy import run_path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
SIZES=(1/256,1/16,1,4,16,32,64,128,256,512)


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    rows, ratios = [], []
    for trial in "AB":
        times={}
        for mode in ("auto","Ring","Tree","NVLS"):
            folder=ROOT/"data/h"/(trial+mode)
            BASE["verify_state"](folder,"h",1,8)
            all_windows={s:[] for s in SIZES}
            for rank in range(8):
                batch=[json.loads(line) for line in (folder/f"rank-{rank:02}.jsonl").read_text().splitlines()]
                if tuple(sorted(x["mib"] for x in batch))!=SIZES:
                    raise ValueError("invalid sweep")
                for row in batch:
                    if (row["case"],row["rank"],row["world"],row["batch"])!=("all_reduce",rank,8,16 if row["mib"]<=4 else 4):
                        raise ValueError("invalid rank")
                    all_windows[row["mib"]].append(row["us"])
            for s,v in all_windows.items():
                us,p90,worst=BASE["aggregate"](v)
                times[mode,s]=us
                alg=s*2**20/us/1000
                rows.append(dict(trial=trial,mode=mode,MiB=s,us=us,p90=p90,worst=worst,alg_GBs=alg,bus_GBs=1.75*alg))
        for size in SIZES:
            ratios.append(dict(trial=trial,MiB=size,auto_us=times["auto",size],
                               **{m+"_vs_auto":times["auto",size]/times[m,size] for m in ("Ring","Tree","NVLS")}))
    BASE["write"](dest/"summary.csv",rows)
    BASE["write"](dest/"ratios.csv",ratios)


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports")
