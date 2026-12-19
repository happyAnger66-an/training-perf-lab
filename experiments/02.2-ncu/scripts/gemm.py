"""Profile exactly one warmed dense BF16 projection."""
import argparse
import torch


def prepare(m):
    torch.manual_seed(42)
    a = torch.randn(m,4096,dtype=torch.bfloat16,device='cuda')
    b = torch.randn(4096,4096,dtype=torch.bfloat16,device='cuda')
    c = torch.empty_like(a)
    def step():
        torch.mm(a,b,out=c)
    for _ in range(64):
        step()
    torch.cuda.synchronize()
    return step


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('m',type=int)
    step = prepare(parser.parse_args().m)
    torch.cuda.nvtx.range_push('projection')
    step()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
