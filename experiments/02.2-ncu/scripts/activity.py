"""Keep only CUDA kernel activity fields, excluding host traces and identifiers."""
import json
import sys
import tempfile
from pathlib import Path
import torch
from gemm import prepare

out = Path(sys.argv[1])
out.mkdir(exist_ok=True)
props = torch.cuda.get_device_properties(0)
meta = dict(sm=props.multi_processor_count,threads_per_sm=props.max_threads_per_multi_processor,
            torch=torch.__version__,cuda=torch.version.cuda,cc=torch.cuda.get_device_capability())
(out / 'device.json').write_text(json.dumps(meta,indent=2))
for m in (1,8,32,64,128,256,512,1024,2048,4096):
    step = prepare(m)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            step()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d)/'trace.json')
        prof.export_chrome_trace(path)
        events = json.loads(Path(path).read_text())['traceEvents']
    rows = []
    for e in events:
        if e.get('cat') != 'kernel':
            continue
        args = e.get('args',{})
        fields = {k:args[k] for k in ('grid','block','registers per thread','shared memory',
                   'blocks per SM','warps per SM','est. achieved occupancy %') if k in args}
        rows.append(dict(m=m,kernel=e['name'],duration_us=e['dur'],**fields))
    if not rows:
        raise RuntimeError("No CUDA kernel activities captured")
    (out / f'activity-{m}.json').write_text(json.dumps(rows,indent=2))
    print(m,len(rows),str(rows[0])[:500],flush=True)
