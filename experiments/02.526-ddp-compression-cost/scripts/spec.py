from itertools import permutations

TRIALS = 'ABCDEF'
MODES = ('native','fp32','dynamic','reuse','post_dynamic','post_reuse')
MICRO = ('cast_new','cast_reuse','divide','writeback','sum32','sum16','fp32','dynamic','reuse')


def sizes(width):
    return [4*width**2*n for n in (7,7,2)]


def order(trial):
    i = TRIALS.index(trial)
    widths = list(permutations((512,1024,2048)))[i]
    modes = [MODES[(i+j)%6] for j in (0,1,5,2,4,3)]
    j = i//2*3
    names = MICRO[j:]+MICRO[:j]
    return widths, modes, names[::-1] if i%2 else names
