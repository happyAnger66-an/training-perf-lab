"""Choose an alternating cycle of cuts; even and odd ownership cannot change."""
from functools import lru_cache


def peak(seq):
    return max(abs(a-b) for a,b in zip(seq,seq[1:]+seq[:1]))


def plan(seq):
    if not 4<=len(seq)<=12 or len(seq)%2 or not all(4096<=n<=7168 for n in seq):
        raise ValueError('expected 4 to 12 cuts in an even cycle')
    # Any cycle can be rotated by an even number of steps to start at index 0.
    @lru_cache(None)
    def solve(mask,last):
        if not mask:
            return abs(seq[last]-seq[0]),()
        best=None
        for j in range(mask.bit_count()%2,len(seq),2):
            if mask&(1<<j):
                later,path=solve(mask^(1<<j),j)
                value=max(abs(seq[last]-seq[j]),later),(j,)+path
                if best is None or value<best:
                    best=value
        return best
    score,order=solve((1<<len(seq))-2,0)
    out=(seq[0],)+tuple(seq[j] for j in order)
    solve.cache_clear()
    if score!=peak(out):
        raise ValueError('unclosed cycle')
    return out


def ordered(seq):
    return tuple(x for ab in zip(sorted(seq[::2]),sorted(seq[1::2])) for x in ab)


def memory(seq):
    return (1<<(((8192+peak(seq))*6144-1).bit_length()))//2**20
