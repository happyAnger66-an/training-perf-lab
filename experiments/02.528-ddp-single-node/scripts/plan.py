"""One host, four adjacent pairs, same 7168/1024 source split as 02.470."""
def schedule(scheme, rank, step, cross):
    if cross or scheme != ('fixed','e001') or not 0 <= rank < 8:
        raise ValueError('expected single-node e001')
    # Peer ranks share seed + 100 + rank//2. Exactly one sends per pair.
    start = 4096*((rank+step)%2)
    return [start,start+4096,0,7168,rank^1,'direct']
