"""Frozen 16-layer BF16 memory budget rule in MiB."""
WIDTH=1024
SHAPES=(4096,5120,6144,7168,7680)
PREFIXES=(0,4,8,12,16)
BUDGET=360


def estimate(n,k,width=WIDTH):
    a=n*width*2/2**20
    w=width**2*2/2**20
    if k==0:
        return 38*a+15*w
    if k==16:
        return 16*a+4*w
    if k not in PREFIXES:
        raise ValueError('unknown prefix')
    return (38-7*k//4)*a+(16-k)*w


def choose(n,budget=BUDGET,width=WIDTH):
    return next((k for k in PREFIXES if estimate(n,k,width)<=budget),None)


if __name__=='__main__':
    for n in SHAPES:
        print(n,[estimate(n,k) for k in PREFIXES],choose(n))
