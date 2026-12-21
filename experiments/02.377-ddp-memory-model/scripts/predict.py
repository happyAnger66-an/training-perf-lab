"""MiB. Fixed before looking at 02.376 results. Calibrated on PPU A of 02.375."""
def predict(where,n):
    if where not in ('head','tail') or n not in (4,8,12):
        raise ValueError('unsupported placement')
    # A four-layer segment stores one input instead of four sets of saved tensors.
    saved=4*(14+14+2)-14
    forward=618-(n//4)*saved
    # At the first recomputation, layers before the segment are still live.
    backward=232+((16-n)//4)*(saved if where=='tail' else 16-14)
    return forward,backward,max(forward,backward)


if __name__=='__main__':
    for where in ('head','tail'):
        for n in (4,8,12):
            print(where,n,*predict(where,n))
