"""Predict net savings for compact T=511+R without fitting to 02.175."""
import csv
from pathlib import Path
from statistics import linear_regression, median

ROOT=Path(__file__).resolve().parents[1]


def points(numbers):
    for n in numbers:
        p,=(ROOT/"experiments").glob(f"02.{n}-*/reports/comparison.csv")
        with p.open() as f:
            for v in csv.DictReader(f):
                t,r=map(int,v["case"][1:].split("_"))
                if v["clock"]=="event" and r:
                    assert t==511+r
                    yield dict(lesson=n,t=t,r=r,base_us=float(v["us"])-float(v["delta_us"]),
                               saved_us=-float(v["delta_us"]),speed=float(v["speed"]),
                               observed_pass=int(v["gate"]=="faster" and int(v["close"])))


def model():
    train=list(points([165,169]))
    assert [x["r"] for x in train]==[4,8,16,24,32,48,64]
    a,b=linear_regression([x["r"] for x in train],[x["saved_us"] for x in train])
    base=median(x["base_us"] for x in train)
    return a,b,base,(base*(1-1/1.03)-b)/a


def predict():
    a,b,base,_=model()
    for split,numbers in (("fit",[165,169]),("heldout",[175])):
        for row in points(numbers):
            saved=a*row["r"]+b
            speed=base/(base-saved)
            yield dict(split=split,**row,pred_saved_us=saved,pred_speed=speed,
                       error_us=row["saved_us"]-saved,pred_pass=int(speed>1.03))


if __name__=="__main__":
    rows=list(predict())
    with (ROOT/"reports/dw-tail-prediction-20261220.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:f"{v:.8f}" if isinstance(v,float) else v for k,v in row.items()})
    print("slope/intercept/median baseline/threshold",model())
    for row in rows[-4:]:
        print(row)
