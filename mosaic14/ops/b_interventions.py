"""Additional full-dev sensitivity checks using the 101 intervention protocol."""
from campaign import SEEDS
from extend import add, jobs, save


def extend_probes():
    source=jobs['b_probe_101']
    if source[-2:]!=['--docs','0']:
        raise ValueError('need full dev')
    for seed in SEEDS[1:]:
        name=f'b_mixed_{seed}'
        if name not in jobs:
            raise KeyError(name)
        add(f'b_probe_{seed}',[arg.replace('_101',f'_{seed}') for arg in source])


if __name__=='__main__':
    extend_probes()
    save()
