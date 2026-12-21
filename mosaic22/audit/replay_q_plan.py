"""Recompute the six-profile generation budget without loading any model inputs.

python -B mosaic22/audit/replay_q_plan.py --allowance 12000 --reserve-nll 0
Optional --mirror points to the private open receipt tree. Only owner.json,
worker.json, and terminal.json are read. Allowance must already account for UTC.
Zero reserve reproduces the generation-only estimate and does not authorize M.
"""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
ORDER = ('shared2001-sql', 'dp6-sql', 'dp6-python', 'shared2001-python',
         'shared2001-documents', 'dp6-documents')


def load(path, expected=None):
    raw = path.read_bytes()
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Unrecognized pilot digest for {path.name}')
    return json.loads(raw)


def recompute(timing, grades, mirror, allowance, reserve):
    def require(cond):
        if not cond:
            raise ValueError('Open pilot evidence or allowance mismatch')

    require(all(math.isfinite(x) and x >= 0 for x in (allowance, reserve)))
    require(timing['stage'] == 'pilot' and timing['short_counted_as_quality'] is False)
    require(set(timing['arms']) == set(ORDER) and len(grades['rows']) == 18)
    costs, stress, strict = {}, {}, {}
    for profile in ORDER:
        arm, domain = profile.split('-')
        block = timing['arms'][profile]
        signed = grades['packages'][f'Q-open-{profile}-pilot']
        require(block['status'] == signed['status'] == 'complete' and not block['missing']
                and not block['timeouts'] and block['terminal_sha256'] == signed['terminal']
                and block['plan_sha256'] == signed['plan'])
        if mirror:
            owner = load(mirror / profile / 'owner.json')
            worker = load(mirror / profile / 'worker.json')
            terminal = load(mirror / profile / 'terminal.json', signed['terminal'])
            wall = (datetime.fromisoformat(worker['utc']) - datetime.fromisoformat(owner['utc'])).total_seconds()
            require(owner['plan_sha256'] == terminal['plan_sha256'] == signed['plan']
                    and [r['case_sha256'] for r in block['cases']] == terminal['receipts']
                    and 0 < worker['startup_wall_s'] <= 96 and abs(worker['startup_wall_s'] - wall) < 1)
        cases = block['cases']
        require(len(cases) == 3)
        cap = 128 if domain == 'sql' else 64
        for i, row in enumerate(cases, 1):
            name = f'open-{domain}-{i:02d}'
            grade, = (r for r in grades['rows'] if r['arm'] == arm and r['case_id'] == name)
            require(row['case_id'] == name and row['case_sha256'] == grade['receipt_sha256']
                    and grade['completed'] and grade['stop'] == row['stop'] == 'eos'
                    and grade['terminal_eos_id'] == row['terminal_eos_id'] in (248046, 248044)
                    and 1 < row['tokens'] == grade['tokens'] <= cap
                    and row['ttft_s'] == grade['ttft_s'] and row['decode_s'] > 0
                    and math.isclose(grade['response_s'], row['ttft_s'] + row['decode_s'])
                    and all(row[k] == grade[k] for k in ('wall_s', 'elapsed_s', 'output_token_sha256')))
            strict[arm, name] = grade['strict']
        costs[profile] = 1.25 * max(max(r['wall_s'], r['elapsed_s']) for r in cases)
        stress[profile] = 1.25 * (max(r['ttft_s'] for r in cases)
                                 + (cap-1) * max(r['decode_s']/(r['tokens']-1) for r in cases))
        require(costs[profile] <= 180)

    def estimate(n, values):
        return 7*120 + 6*180 + (n-1)*sum(values.values())

    n = max((i for i in range(1, 31) if estimate(i, costs)+reserve <= allowance), default=0)
    discordant = sum(strict['dp6', k] != strict['shared2001', k] for a, k in strict if a == 'dp6')

    def power(m, p, d):
        if not m or p < d:
            return None
        shift = d * math.sqrt(m / (p - d*d))
        return sum(math.erfc((1.959963984540054+x)/math.sqrt(2))/2 for x in (shift, -shift))

    return dict(guarded_s=costs, conditional_n=n, startup_checked=bool(mirror),
                generation_s=estimate(n, costs) if n else None,
                full_cap_sensitivity_s=estimate(n, stress) if n else None,
                nll_reserve_s=reserve, open_discordance=discordant/9,
                scenario_power=[dict(delta=d, discordance=p, domain=power(n, p, d), macro=power(3*n, p, d))
                                for d in (.1, .2) for p in (.25, .50, .75, discordant/9)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allowance', type=float, required=True)
    parser.add_argument('--reserve-nll', type=float, required=True)
    parser.add_argument('--mirror', type=Path)
    parser.add_argument('--timing', type=Path, default=HERE.parent/'results/Q-open-pilot/summary.json')
    args = parser.parse_args()
    print(json.dumps(recompute(
        load(args.timing, 'a10345c1a37446f49ec05ba9888eb645fa313263e0dc8162a1aa81903de680f1'),
        load(HERE/'Q-open-scored.json', '8c4b466b8ad7aa45bbb3e5445e33191fe1684bae7085718882c2b16b985a1173'),
        args.mirror, args.allowance, args.reserve_nll), indent=2, allow_nan=False))
