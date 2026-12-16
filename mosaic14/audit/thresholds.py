"""Point and separate uncertainty checks on the same paired comparison."""
import math
from statistics import fmean, stdev
if __package__:
    from .paired import CRITICAL
else:
    from paired import CRITICAL


def thresholds(comp, ratio, reference, wall):
    upper = max(comp['seed_ci_pct'][1], comp['doc_ci_pct'][1])
    logs = [math.log(p['speed_ratio']) for p in comp['pairs']]
    n = len(logs)
    margin = CRITICAL[n-1]*stdev(logs)/math.sqrt(n)
    slow, fast = (math.exp(fmean(logs)+side*margin) for side in (-1,1))

    def check(eligible, limit, speed=False):
        if not eligible or comp['delta_nll'] > math.log1p(limit/100):
            return 'нет'
        if upper > limit or (speed and slow < 1.2):
            return 'по точке'
        return 'устойчиво'

    size = check(ratio <= .8,3) if not wall and reference=='wide' else '—'
    timed = '—'
    if wall == 48:
        timed = check(True,-3) if ratio == 1 else 'разный размер'
    speed = check(comp['speed_ratio'] >= 1.2,3,True)
    return [f'[{slow:.3f}, {fast:.3f}]',size,timed,speed]
