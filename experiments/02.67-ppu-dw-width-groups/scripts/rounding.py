"""Replay the outlying BF16 rounding case on CPU, using bounded exact integer products."""
import json
from pathlib import Path
from runpy import run_path
import struct

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT/"scripts/analyze.py"))


def bits(x):
    return struct.unpack("<I",struct.pack("<f",x))[0]


def replay():
    import torch
    torch.set_num_threads(2)
    rows=[x for x in map(json.loads,(ROOT/"data/measure/run-42.jsonl").read_text().splitlines())
          if x.get("changed")]
    assert len(rows)==6 and len({(x["ref"],x["scale"],x["changed"]) for x in rows})==1
    r=rows[0]
    t,l,p,h=r["t"],r["l"],r["p"],r["h"]
    widths=M["WIDTHS"][p]
    torch.manual_seed(r["seed"])
    def sample(rows,cols):
        return torch.randint(0,2,(rows,cols),dtype=torch.int32).float()*2-1
    u=[sample(t,l) for _ in widths]
    q=[sample(l,w) for w in widths]
    x=sample(t,h)
    g=torch.cat([a@b for a,b in zip(u,q)],dim=1).bfloat16().float()
    ideal=8192/(r["ref"]+1.e-6)
    assert bits(r["scale"])-bits(ideal)==1
    energy=0
    total={}
    for block in g.split(256,dim=1):
        d=block.T@x
        energy+=int(d.double().square().sum())
        a=(d*r["scale"]).bfloat16()
        b=(d*ideal).bfloat16()
        values,counts=d[a!=b].abs().unique(return_counts=True)
        for v,count in zip(values.tolist(),counts.tolist()):
            total[int(v)]=total.get(int(v),0)+count
    assert energy**.5==r["ref"] and sum(total.values())==r["changed"]
    return [dict(abs_dw=v,count=n,actual=abs(float(torch.tensor(v*r["scale"]).bfloat16())),
                 ideal=abs(float(torch.tensor(v*ideal).bfloat16())),
                 scale_bits=hex(bits(r["scale"])),ideal_scale_bits=hex(bits(ideal)))
            for v,n in sorted(total.items())]


if __name__=="__main__":
    M["write"](ROOT/"reports/rounding.csv",replay())
