"""Compare the paired ReLU schedules and the 2x2 kernel controls."""
import csv
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]


def read(n,file):
    root,=(ROOT/"experiments").glob(f"02.{n}-*")
    with (root/"reports"/(file+".csv")).open() as f:
        return list(csv.DictReader(f))


def factorial():
    times={(v["tag"],v["case"]):float(v["us"]) for v in read(243,"runs") if v["clock"]=="event"}
    for tag in ("42","43","142","143","a","b"):
        a,b,c,d=(times[tag,f"t540_{i}"] for i in range(4))
        delta=a-b-c+d
        yield dict(tag=tag,full=a,lt=b,joint=c,both=d,speed=a/d,interaction_us=delta,
                   fraction=delta/a,additive=int(abs(delta/a)<.02))


def schedules():
    for n,offset in [(249,0),(251,400)]:
        values=read(n,"precision")
        times={(v["tag"],v["case"]):float(v["us"]) for v in read(n,"runs") if v["clock"]=="event"}
        for seed in ("42","43","142","143"):
            for i,cutoff in enumerate((256,128,64)):
                case=f"t540_{i}"
                points={int(v["i"]):v for v in values if v["seed"]==seed and v["case"]==case}
                def tail(key):
                    return median(float(points[j][key]) for j in (640,672,704,736,768))
                if not i:
                    baseline=tail("delivery")
                error=tail("delivery")
                start=next(step for step in sorted(points) if float(points[step]["delivery"])==
                           min(float(z["delivery"]) for z in points.values()))
                yield dict(lesson=n,init=int(seed)+offset,drop_step=cutoff+1,step_us=times[seed,case],
                           train128=points[128]["train"],train768=points[768]["train"],
                           hold128=points[128]["delivery"],hold768=points[768]["delivery"],
                           best_observed=start,tail_mse=error,relative_reduction=1-error/baseline)


def write(f,fn):
    data=list(fn())
    writer=csv.DictWriter(f,fieldnames=data[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)


if __name__=="__main__":
    for fn in (factorial,schedules):
        with (ROOT/"reports"/f"relu-{fn.__name__}-20261220.csv").open("w") as stream:
            write(stream,fn)
