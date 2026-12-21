"""Test producer limits with a longer, completely drained 36-step DDP window."""
from pathlib import Path
from runpy import run_path
import sys

C=run_path(str(Path(__file__).resolve().parents[2]/'02.427-ddp-pin-credit/scripts/bench.py'))
CASES={f'heavy_{mode}':('heavy','direct') for mode in ('loader','pin','keep1','cap2','cap4')}


class Long(C['Credit']):
    def finish(self):
        if self.pending or self.calls not in (0,36):
            raise ValueError('incomplete long window')
        return dict(work=self.producer_ns,calls=self.calls,cap=self.cap,joins=self.joins,
                    join_ns=self.join_ns,submitted=self.submitted,reset=self.reset,before=self.baseline)


if __name__=='__main__':
    C['LIB']['run'](Path(sys.argv[1]),sys.argv[2],number=428,cases=CASES,source=Long,
                    setup=C['setup'],steps=36,repeats=5)
