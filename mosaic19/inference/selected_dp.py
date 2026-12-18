"""One dev run of the externally selected #5295 DP6 configuration."""
import argparse
from .frozen import PLANS, plan_file


def command(name, hot):
    tag = f'dp6_{name}_compact' + ('hot' if hot else '')
    return ['--dp','--dp-plan',name,'--ordered-bank','--dense','4','--cap','0',
            '--chunk','256','--allocator-guard','--sliced-attn','--ple','1',
            '--compact-ple','--docs','17','--prose','--sql','--contexts','64',
            '2048','8192','--repeats','3','--decode','8','--tag',tag] + (['--hot'] if hot else [])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name',choices=PLANS)
    parser.add_argument('--hot',action='store_true')
    args = parser.parse_args()
    plan_file(args.name)
    from .run import main
    main(command(args.name,args.hot))
