"""Summarize static loads before the first FMA. No inference about runtime stalls."""
import csv
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]


def analyze(text):
    a,b=text.split("#replicate\n")
    if not a.startswith("#measure\n") or a.removeprefix("#measure\n")!=b:
        raise ValueError("ISA mismatch across builds")
    rows=[]
    for section in re.split("^@",b,flags=re.M)[1:]:
        name,*lines=section.splitlines()
        u=int(re.match(r"_Z10last_outerILi48ELi(\d+)EE",name)[1])
        ops=[v.split()[1] for v in lines]
        # Ignore the vector of four FP32 values loaded from dW.
        loads=[i for i,v in enumerate(ops) if v.startswith(("vmem.ld.b16","vmem.ld.b32x2"))]
        fma=ops.index("v.fma.f32.rtte")
        store=next(i for i,v in enumerate(ops) if v.startswith("vmem.st."))
        assert len(loads)==2*u and max(loads)<store
        assert ops.count("v.fma.f32.rtte")==4*u+2
        rows.append(dict(unroll=u,static_inst=len(ops),input_loads=len(loads),
                         loads_before_first_fma=sum(i<fma for i in loads),
                         wait_before_store=ops[:store].count("s.wait"),
                         cond_br_before_store=ops[:store].count("s.cbr.az")))
    assert [v["unroll"] for v in rows]==[1,4,8,16,48]
    return rows


if __name__=="__main__":
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"data/unroll-isa.txt"
    rows=analyze(path.read_text())
    w=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
