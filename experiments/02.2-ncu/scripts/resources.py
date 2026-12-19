"""Run on the same CUDA device before profiling."""
import json
import torch

p = torch.cuda.get_device_properties(0)
print(json.dumps({key:getattr(p,key) for key in (
    'regs_per_multiprocessor','shared_memory_per_multiprocessor',
    'max_threads_per_multi_processor','warp_size')},indent=2))
