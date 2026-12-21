"""Independent 8 MiB replication of the placement factorial."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.452-host-affinity/scripts/bench.py'))

if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],size=8,number=453)
