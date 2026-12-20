"""Compare rotation of equivalent 8-step graph instances across dW policies."""
import csv
import json
from pathlib import Path
from runpy import run_path
from statistics import median,mean

ROOT=Path(__file__).resolve().parents[1]


def read(folder,name):
    with (folder/"reports"/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def compare(n):
    base,=(ROOT/"experiments").glob(f"02.{n}-*")
    prof,=(ROOT/"experiments").glob(f"02.{n+1}-*")
    spec=run_path(str(base/"scripts/analyze.py"))
    cases=spec["CASES"]
    strategies=dict(zip(cases,spec["STRATEGIES"],strict=True))
    timings=read(base,"comparison")+read(base,"runs")
    us={(x["case"],x["clock"],x["tag"]):float(x["us"]) for x in timings}
    events=read(prof,"calls")
    bias={(x["case"],x["tag"]):float(x["bias"]) for x in read(prof,"summary")}
    runs=[x for f in (base/"data").glob("*/run-*.jsonl")
          for x in map(json.loads,f.read_text().splitlines()) if x["round"]==1]
    for c,(policy,width) in strategies.items():
        ref=cases[0]
        parts=[8]
        cuts=[8]
        gaps={8:[]}
        def ratio(tag):
            return us[ref,"event",tag]/us[c,"event",tag]
        setup=[x["setup_us"] for x in runs if x["case"]==c]
        assert len(setup)==4
        # gap_us also includes gaps inside the step. Use adjacent start/end times
        # for the inter-step part alone, excluding the final step of each replay run.
        inner,boundary=[],[]
        for tag,name in (("a","measure"),("b","replicate")):
            path=prof/"data"/name/"events.jsonl"
            raw,=[x for x in map(json.loads,path.read_text().splitlines()) if x["case"]==c]
            ev=raw["events"]
            i=0
            for x in events:
                if x["case"]!=c or x["tag"]!=tag:
                    continue
                i+=int(x["events"])
                if i<len(ev):
                    dt=ev[i][1]-(ev[i-1][1]+ev[i-1][2])
                    assert dt>=0
                    slot=int(x["slot"])+1
                    if slot in cuts:
                        boundary.append(dt)
                        gaps[slot].append(dt)
                    else:
                        inner.append(dt)
            assert i==len(ev)
        assert len(boundary)==2*(96*len(parts)-1)
        assert len(inner)==2*(768-96)
        probes=[x["probe"] for x in runs if x["case"]==c]
        allocated=[x["allocated_after"]-x["allocated_before"] for x in probes]
        reserved=[x["reserved_after"]-x["reserved_before"] for x in probes]
        peak=[x["peak"]-x["allocated_before"] for x in probes]
        assert all(x["copies"]==width and x["width"]==8 for x in probes)
        ab=[ratio(k) for k in ("a","b")]
        seed_ratios=[ratio(str(k)) for k in (42,43,142,143)]
        yield dict(lesson=n,case=c,policy=policy,copies=width,
                   max_peak_delta=max(peak),allocated_delta=median(allocated),reserved_delta=median(reserved),
                   setup_us=median(setup),us=us[c,"event","both"],wall=us[c,"wall","both"],
                   reference=ref,speed_vs_ref=ratio("both"),a=ab[0],b=ab[1],gate=spec["BASE"]["gate"](ab,seed_ratios),
                   boundary_n=len(boundary),boundary_us=mean(boundary),median_boundary_us=median(boundary),
                   per_cut_us='/'.join(f'{mean(gaps[k]):.4f}' for k in cuts),
                   inside_us=mean(inner) if inner else "",max_bias=max(abs(bias[c,k]) for k in ("a","b")))


def write(rows,out):
    writer=csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:f"{v:.6f}" if isinstance(v,float) else v for k,v in row.items()})


if __name__=="__main__":
    with (ROOT/"reports/graph-instances-20261220.csv").open("w") as f:
        write([row for n in (197,199,201) for row in compare(n)],f)
