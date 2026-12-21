"""Recompute the before-opening continuation budget from open GPU timings."""

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run

DOMAINS = ('sql','python','documents')
RECIPE_ORDER = (
    ('shared2001',100), ('dp6',100), ('frozen2001',100), ('private2001',25), ('owner2001',25),
)
OPTIONAL = ('dd5_diagnostics','teacher_diagnostics','teacher_generation')


def end_timestamp(start, seconds):
    return (start + timedelta(seconds=seconds)).isoformat()


def compute(args):
    pilot = json.loads(run.read_checked(args.pilot,args.pilot_sha))
    calibration = json.loads(run.read_checked(args.calibration,args.calibration_sha))
    if pilot['status'] != 'open_pilot_planning_only' or pilot['n_each_domain'] != 100:
        raise ValueError('full open primary capacity receipt is required')
    start = datetime.fromisoformat(args.start_utc)
    cutoff = datetime.fromisoformat(args.queue_cutoff)
    if start.tzinfo is None or cutoff.tzinfo is None or cutoff <= start:
        raise ValueError('invalid absolute UTC capacity window')
    seconds = (cutoff-start).total_seconds()
    estimates = dict(pilot['estimates'])
    baseline = {domain:max(e['task_s_conservative'][domain] for e in estimates.values()) for domain in DOMAINS}
    for arm in ('frozen2001','private2001','owner2001'):
        entry = calibration['metrics'][arm]
        by_domain = entry['per_domain_seconds']
        if (entry['exact_token_binding'] != 6 or entry['statuses'] != {'ok':6}
            or set(by_domain) != set(DOMAINS)
            or any(len(by_domain[domain]) != 2 or min(by_domain[domain]) <= 0 for domain in DOMAINS)):
            raise ValueError(f'open calibration incomplete: {arm}')
        overhead = entry['receipt_seconds'] - sum(sum(values) for values in by_domain.values())
        if overhead < entry['assembly_seconds']:
            raise ValueError(f'inconsistent assembly/receipt timing: {arm}')
        estimates[arm] = dict(
            load_s_conservative=overhead,
            task_s_conservative={domain:max(max(by_domain[domain]),baseline[domain]) for domain in DOMAINS},
            sample_max_by_domain={domain:max(by_domain[domain]) for domain in DOMAINS},
            overhead_method='Open successful receipt less task elapsed time',
        )

    reserve = .20*seconds
    spendable = seconds-reserve
    offset = 0.0
    schedule = []
    for arm,n in RECIPE_ORDER:
        cell = estimates[arm]
        arm_s = cell['load_s_conservative'] + n*sum(cell['task_s_conservative'].values())
        schedule.append(dict(id=arm,tasks=3*n,seconds=arm_s,estimate=cell))
        offset += arm_s
        schedule[-1]['projected_finish_utc'] = end_timestamp(start,offset)
    required_seconds = offset
    optional = {}
    if args.optional_budget is not None:
        data = json.loads(run.read_checked(args.optional_budget,args.optional_budget_sha))
        if tuple(data) != OPTIONAL:
            raise ValueError('optional budget must follow Conductor #5773 order')
        prior_stage = None
        for stage, item in data.items():
            value = item['seconds']
            if value is not None and (type(value) not in (int,float) or not 0 < value <= seconds):
                raise ValueError(f'invalid optional timing estimate: {stage}')
            if prior_stage is not None:
                optional[stage] = dict(**item, capacity_status='prior_stage_unresolved', prior_stage=prior_stage)
                continue
            if value is None:
                optional[stage] = dict(**item,capacity_status='estimate_pending')
                prior_stage = stage
                continue
            fits = offset+value <= spendable
            optional[stage] = dict(**item, capacity_status='fits' if fits else 'outside_reserved_window',
                                   projected_finish_utc=end_timestamp(start,offset+value))
            if fits:
                offset += value
            else:
                prior_stage = stage

    return dict(
        state='complete_eta_input' if len(optional)==len(OPTIONAL) and all(t['seconds'] is not None for t in optional.values())
        else 'preliminary_before_teacher_and_diagnostic_estimates',
        decision='Time forecast only. Conductor admits jobs in #5772/#5773 order.',
        sources={'pilot_sha256':args.pilot_sha,'calibration_sha256':args.calibration_sha,
                 'optional_budget_sha256':args.optional_budget_sha},
        assumed_continuation_start_utc=start.isoformat(), queue_cutoff_utc=cutoff.isoformat(),
        seconds_to_cutoff=seconds,safety_reserve_seconds=reserve,spendable_seconds=spendable,
        required=schedule,required_seconds=required_seconds,
        capacity_after_required_with_reserve_s=spendable-required_seconds,
        optional=optional,
        assumptions=['RUN-02 uses the pilot p90 by domain/arm.',
                     'RUN-05 arms use max(open sample max, maximum of the two RUN-02 domain p90s).',
                     'Overhead is included; the 20% reserve applies to the remaining continuation window.',
                     'The cutoff already excludes the separate one-hour reporting window.'],
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pilot',type=Path,required=True)
    cli.add_argument('--pilot-sha',required=True)
    cli.add_argument('--calibration',type=Path,required=True)
    cli.add_argument('--calibration-sha',required=True)
    cli.add_argument('--start-utc',required=True)
    cli.add_argument('--queue-cutoff',default='2026-12-21T16:10:33Z')
    cli.add_argument('--optional-budget',type=Path)
    cli.add_argument('--optional-budget-sha')
    cli.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    if bool(args.optional_budget) != bool(args.optional_budget_sha):
        cli.error('optional budget and SHA must be supplied together')
    run.atomic_row(args.output,compute(args))
