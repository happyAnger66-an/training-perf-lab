"""MiB for one active input pool, BF16 activations and FP32 targets/loss.
Structural hypotheses frozen from the 7168 x 1024 measurements.
"""


def predict(place,path,n,width):
    if place not in ('plain','head','tail','all') or path not in ('square','manual','mse'):
        raise ValueError('unknown case')
    a=2*n*width/2**20
    w=2*width**2/2**20
    # One input + one target = 3a. Each regular layer saves 2a+w.
    # Deduplicate the first input and omit its weight if the input needs no grad.
    # Checkpoint segments save one boundary (shared initial input counted once).
    saved={'plain':15*(2*a+w)+a,'head':8*(2*a+w)+a,
           'tail':7*(2*a+w)+3*a,'all':3*a}[place]
    floor=3*a+saved
    forward=floor+(4 if path=='manual' else 6)*a
    loss=floor+(8 if path=='square' else 4)*a
    block4=floor+(10*a+4*w if place in ('tail','all') else 3*a)
    peaks=dict(forward=forward,loss=loss,block4=block4)
    return dict(**peaks,peak=max(peaks.values()))
