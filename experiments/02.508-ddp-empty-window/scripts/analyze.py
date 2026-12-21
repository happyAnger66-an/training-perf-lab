"""Replay empty-gradient and retained-gradient forecasts for the same windows."""
from pathlib import Path
from runpy import run_path
import csv

ROOT=Path(__file__).resolve().parents[1]
SHARED=run_path(str(ROOT.parent/'02.507-ddp-shared-model/scripts/analyze.py'))
LIB=SHARED['LIB']


def main(dest):
    SHARED['shared'](ROOT,dest,True)
    with (dest/'transfer.csv').open() as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        pred=LIB['LIB']['predict'](int(r['cut']),'N')
        r.update(first=pred,first_error=abs(float(r['requested'])-pred))
    LIB['WRITE'](dest/'first.csv',rows)


if __name__=='__main__':
    main(ROOT/'reports')
