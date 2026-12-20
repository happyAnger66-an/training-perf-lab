"""Validate two-stream makespans for immediate and delayed partial reduction."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.22-ppu-producer/scripts/analyze.py"))
BASE,BUILDS,SEEDS,SHAPES,aggregate=(M[k] for k in ("BASE","BUILDS","SEEDS","SHAPES","aggregate"))
MODES=("serial1","serial4","p1","p4","pack","early")
COMPARE={"serial_speed":("serial1","serial4"),"arrival_speed":("p1","p4"),
         "pack_speed":("p4","pack"),"early_speed":("p4","early")}


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={}
    for name,seeds in zip(("measure","replicate"),BUILDS.values()):
        runs.update(M["parse"](data/name,seeds,MODES))
    for f in ("sdk.txt","compiler.txt","resources.csv"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    observed,summary=[],[]
    for sh in SHAPES:
        dims=dict(zip(("t","h","o","l"),sh))
        for tag,members in [*BUILDS.items(),("both",BUILDS)]:
            for mode in MODES:
                runs[tag,sh,mode]=aggregate([runs[s,sh,mode] for s in members])
        for tag in (*SEEDS,*BUILDS,"both"):
            for mode in MODES:
                a=runs[tag,sh,mode]
                observed.append(dict(**dims,tag=tag,mode=mode,g1=a[0],g2=a[1],g3=a[2],g4=a[3],done=a[4],tail=a[5]))
        row=dict(**dims)
        for mode in MODES:
            row[mode+"_us"]=runs["both",sh,mode][4]
        for key,(base,test) in COMPARE.items():
            def ratio(tag):
                return runs[tag,sh,base][4]/runs[tag,sh,test][4]
            row[key]=ratio("both")
            row[key+"_gate"]=BASE["gate"]([ratio(s) for s in BUILDS],[ratio(s) for s in SEEDS])
        for k,i in (("g4",3),("tail",5),("done",4)):
            row["p4_saved_"+k]=runs["both",sh,"p1"][i]-runs["both",sh,"p4"][i]
        summary.append(row)
    for name,rows in (("events",observed),("comparison",summary)):
        run_path(str(ROOT.parent/"02.32-ppu-dw-rounding/scripts/analyze.py"))["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
