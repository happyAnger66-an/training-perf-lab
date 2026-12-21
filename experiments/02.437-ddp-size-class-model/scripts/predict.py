"""Candidate active host memory model. Byte counts, no fitting on holdouts."""
from collections import Counter


def bins(rows):
    if rows<=0:
        raise ValueError('positive rows required')
    return Counter(1<<((rows*1024*b-1).bit_length()) for b in (2,4))


def forecast(rows,k=2):
    if not rows or not 1<=k<=len(rows):
        raise ValueError('invalid credit window')
    peak=Counter()
    adjacent=0
    batches=[bins(n) for n in rows]
    for i in range(len(rows)-k+1):
        window=sum(batches[i:i+k],Counter())
        peak|=window
        adjacent=max(adjacent,sum(b*n for b,n in window.items()))
    return adjacent,sum(b*n for b,n in peak.items())
