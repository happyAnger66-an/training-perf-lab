"""Check the frozen transfer forecast against complete training records."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.504-ddp-reduced-set/scripts/analyze.py'))


def shared(root,dest,empty):
    def check(r):
        if r['models']!=2 or r['empty'] is not empty:
            raise ValueError('unexpected model count or initialization')
        if empty:
            LIB['PRE']['request'](r)
            if r['storages']:
                raise ValueError('unexpected gradient views')
            return LIB['LIB']['LIB']['LIB']['check'](r)
        return LIB['check'](r)

    LIB['analyze'](root,dest,504,(2048,2432,2516,2528,2560,2624),'NZ',check)


def main(dest):
    shared(ROOT,dest,False)


if __name__=='__main__':
    main(ROOT/'reports')
