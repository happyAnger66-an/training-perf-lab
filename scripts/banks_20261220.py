"""Summarize time, input residency and the generalization gap for replays."""
import csv
import json
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
LESSONS=range(269,282,2)


def collect(lesson):
    path,=(ROOT/"experiments").glob(f"02.{lesson}-*")
    cfg=run_path(str(path/"scripts/analyze.py"))
    raw={}
    for f in sorted(path.glob("data/*/run-*.jsonl")):
        for x in map(json.loads,f.read_text().splitlines()):
            if x["round"]==1:
                key=x["case"],x["seed"]
                assert key not in raw
                raw[key]=x
    with (path/"reports"/"comparison.csv").open() as f:
        timing={(r["case"],r["clock"]):r for r in csv.DictReader(f)}
    trace,=(ROOT/"experiments").glob(f"02.{lesson+1}-*")
    with (trace/"reports"/"summary.csv").open() as f:
        phases={(r["case"],r["tag"]):r for r in csv.DictReader(f)}
    for j,case in enumerate(cfg["CASES"]):
        rows=[raw[case,s] for s in cfg["SEEDS"]]
        banks=cfg["BANKS"][j]
        copies=cfg["STRATEGIES"][j][1]
        assert all(x["probe"]["banks"]==banks and x["probe"]["copies"]==copies for x in rows)
        data=rows[0]["probe"]["input_bytes"]
        nx=cfg.get("X_COUNT",cfg["BANKS"])[j]
        ny=cfg.get("Y_COUNT",cfg["BANKS"])[j]
        assert data==sum(cfg["TIMES"])*(512*nx+256*ny)*2
        assert 96%banks==0
        info=dict(lesson=lesson,case=case,seed_offset=cfg["SEED_OFFSET"],decay=cfg["CUTOFF"][j]+1,
                  banks=banks,graphs=copies,x_count=nx,y_count=ny,distinct_rows=banks*sum(cfg["TIMES"]),passes=96//banks,
                  input_bytes=data,stage_bytes=rows[0]["probe"].get("stage_bytes",0),
                  copies_per_group=rows[0]["probe"].get("transfers",0))
        event=timing[case,"event"]
        wall=timing[case,"wall"]
        def tail(c,seed,key):
            return median(v[key] for v in raw[c,seed]["checks"] if v["i"] in cfg["TAIL"])
        ratios=[tail(case,s,"delivery")/tail(cfg["CASES"][0],s,"delivery") for s in cfg["SEEDS"]]
        setup=median(x["setup_us"] for x in rows)/1000
        train=median(tail(case,s,"train") for s in cfg["SEEDS"])
        delivery=median(tail(case,s,"delivery") for s in cfg["SEEDS"])
        test=median(tail(case,s,"test") for s in cfg["SEEDS"])
        end=dict(**info,setup_ms=setup,event_us=float(event["us"]),wall_us=float(wall["us"]),
                 speed=float(event["speed"]),timing_gate=event["gate"],common_train=train,
                 validation=test,rounded_validation=delivery,paired_drop_min=1-max(ratios),
                 paired_drop_max=1-min(ratios),quality_pass=int(max(ratios)<.97))
        max_bias=max(abs(float(phases[case,tag]["bias"])) for tag in ("a","b"))
        end.update(max_trace_bias=max_bias,trace_timing_ok=int(max_bias<=.05))
        for k in ("fwd1_us","fwd2_us","dw1_us","dw2_us","dx_us","gap_us","span_us"):
            end[k]=float(phases[case,"both"][k]) if max_bias<=.05 else ""
        end["copy_us"]=float(phases[case,"both"].get("copy_us",0)) if max_bias<=.05 else ""
        end["copy_bytes_per_window"]=96*end["stage_bytes"]
        total=[setup+float(wall["us"])*.768*n for n in (1,10,100)]
        if not j:
            base=total
        for windows,t,ref in zip((1,10,100),total,base):
            end[f"estimate_{windows}_ms"]=t
            end[f"estimate_{windows}_speed"]=ref/t
        curve=[]
        for i,step in enumerate(cfg["STEPS"]):
            values=[x["checks"][i] for x in rows]
            assert all(v["i"]==step for v in values)
            curve.append(dict(**info,step=step,unique_rows=min(8*banks,step)*540,
                              **{k:median(v[k] for v in values) for k in ("train","test","delivery")}))
        yield end,curve


def write(f,rows):
    writer=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v,".12g") if isinstance(v,float) else v for k,v in row.items()})


if __name__=="__main__":
    items=[pair for n in LESSONS for pair in collect(n)]
    for key,rows in (("endpoints",[r for r,_ in items]),("curves",[r for _,curve in items for r in curve])):
        with (ROOT/"reports"/f"banks-{key}-20261220.csv").open("w") as f:
            write(f,rows)
