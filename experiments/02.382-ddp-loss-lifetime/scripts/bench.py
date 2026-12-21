"""Run with the common 02.380 probe and model."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.380-ddp-loss-paths/scripts/bench.py'))
import torch

CASES={f'{place}_{path}':(place,path) for place in ['plain','head','tail','all']
       for path in ['square','release','dot','manual','mse']}


class ResidualSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx,diff):
        ctx.save_for_backward(diff)
        return diff.square().sum()

    @staticmethod
    def backward(ctx,g):
        diff,=ctx.saved_tensors
        return diff*(2*g)


def objective(path,pred,y):
    if path=='square':
        return (pred-y).square().sum()
    if path=='mse':
        return torch.nn.functional.mse_loss(pred,y,reduction='sum')
    diff=pred-y
    del pred
    if path=='release':
        return diff.square().sum()
    if path=='dot':
        flat=diff.flatten()
        return torch.dot(flat,flat)
    if path=='manual':
        return ResidualSum.apply(diff)
    raise ValueError(path)


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=382,cases=CASES,loss_fn=objective)
