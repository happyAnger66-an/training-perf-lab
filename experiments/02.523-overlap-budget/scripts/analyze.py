"""Decompose overlap gains within each matched window from lesson 02.522."""
from math import isclose
from pathlib import Path
from runpy import run_path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / '02.522-h200-overlap-ctas'
LAB = run_path(str(SOURCE / 'scripts/analyze.py'))


def decompose(row):
    ideal = max(row['mm'], row['ar'])
    budget = row['serial'] - ideal
    extra = row['concurrent'] - ideal
    saved = row['serial'] - row['concurrent']
    if not isclose(budget-extra, saved, abs_tol=1e-8):
        raise ValueError('time accounting failed')
    return dict(mm_us=row['mm'], ar_us=row['ar'], serial_us=row['serial'],
                async_us=row['concurrent'], ideal_us=ideal, budget_us=budget,
                extra_us=extra, saved_us=saved, speed=row['serial']/row['concurrent'])


def replay(dest):
    data = SOURCE / 'data'
    LAB['preflight'](data)
    windows, summary = [], []
    for nodes in (1,2):
        for trial in 'AB':
            folder = data / f'{nodes}8base{trial}'
            for j in range(nodes):
                LAB['check_node'](folder,j,'base')
            samples = list(LAB['BENCH']['process'](folder,'h',nodes,trial))
            for count,mib in LAB['BENCH']['CASES']:
                key = dict(nodes=nodes,local=8,trial=trial,gemms=count,MiB=mib)
                rows = [dict(**key,window=r['round'],**decompose(r)) for r in samples
                        if (r['repeat'],r['MiB'])==(count,mib)]
                if len(rows)!=9:
                    raise ValueError('incomplete windows')
                windows.extend(rows)
                summary.append(dict(**key,median_saved_us=median(r['saved_us'] for r in rows),
                                    median_speed=median(r['speed'] for r in rows),
                                    wins=sum(r['saved_us']>0 for r in rows)))
    dest.mkdir(parents=True,exist_ok=True)
    LAB['LIB']['write'](dest/'windows.csv',windows)
    LAB['LIB']['write'](dest/'summary.csv',summary)


if __name__=='__main__':
    replay(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
