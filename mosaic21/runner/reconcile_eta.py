"""Audit the operator's before-opening continuation forecast."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import plan_eta
import run


def check(value, label):
    if not value:
        raise ValueError(f'RUN-06 forecast {label}')


def near(a,b):
    return math.isclose(a,b,abs_tol=1e-5,rel_tol=0)


def main(args):
    forecast = json.loads(run.read_checked(args.forecast,args.forecast_sha))
    phases = forecast['ordered_admitted']
    optional = forecast['optional_for_conductor']
    check([job['package'] for job in phases]==['primary','negative','mechanism'], 'admitted priority')
    check([job['package'] for job in optional]==['diagnostics_dd5','diagnostics_teacher','teacher_subset'],
          'optional priority')
    check([job['tasks_per_domain'] for job in phases]==[100,100,25]
          and [list(sorted(job['arms'])) for job in phases]==[['dp6','shared2001'],['frozen2001'],['owner2001','private2001']],
          'immutable cohort')
    start = datetime.fromisoformat(forecast['forecast_utc'])
    cutoff = datetime.fromisoformat(forecast['watchdog_cutoff_utc'])
    stop = datetime.fromisoformat(forecast['absolute_gpu_stop_utc'])
    reserve = forecast['reserve_fraction']
    check(reserve==.20 and (stop-cutoff).total_seconds()==forecast['report_reserve_seconds']==3600,
          'reserve or deadlines')
    previous = start
    for stage in phases:
        a = datetime.fromisoformat(stage['start_utc'])
        b = datetime.fromisoformat(stage['finish_utc'])
        check(a==previous and near(sum(stage['arms'].values()),stage['seconds'])
              and near(stage['seconds']*(1+reserve),stage['seconds_with_reserve'])
              and near((b-a).total_seconds(),stage['seconds_with_reserve']), f'timing {stage["package"]}')
        previous = b
    check(near((cutoff-previous).total_seconds(),forecast['available_seconds_after_admitted']),
          'available seconds after admitted')
    check(all(near(job['projected_seconds']*(1+reserve),job['projected_seconds_with_reserve']) for job in optional),
          'optional timing')
    pilot = forecast['teacher_open_calibration']
    check(pilot['open_pilot_complete'] and pilot['timeout_count']==0 and not pilot['full_cap_fits_180_per_domain']
          and set(pilot['p90_cap_seconds_by_domain'])==set(plan_eta.DOMAINS)
          and all(value>180 for value in pilot['p90_cap_seconds_by_domain'].values()), 'teacher timing scope')
    check(near(pilot['subset_hard_task_budget_seconds'],
               75*180 + sum(pilot['startup_seconds'].values()))
          and near(pilot['projected_diagnostics_seconds'],optional[1]['projected_seconds'])
          and near(pilot['subset_hard_task_budget_seconds'],optional[2]['projected_seconds']),
          'teacher cost accounting')

    local = plan_eta.compute(argparse.Namespace(
        pilot=args.pilot,pilot_sha=args.pilot_sha,calibration=args.calibration,calibration_sha=args.calibration_sha,
        start_utc=forecast['forecast_utc'],queue_cutoff=forecast['watchdog_cutoff_utc'],
        optional_budget=None,optional_budget_sha=None,
    ))
    base = {item['id']:item['seconds'] for item in local['required']}
    expected = {arm:time for job in phases for arm,time in job['arms'].items()}
    discrepancy = {arm:expected[arm]-base[arm] for arm in expected}
    check(all(near(discrepancy[arm],0) for arm in ('dp6','shared2001')), 'independent primary p90 estimate')
    admitted_s = sum(job['seconds'] for job in phases)
    optional_s = sum(job['projected_seconds'] for job in optional)
    available = (cutoff-start).total_seconds()
    result = dict(
        state='operator_before_opening_forecast_cross_checked',
        source_forecast_sha256=args.forecast_sha, pilot_sha256=args.pilot_sha,
        ablation_calibration_sha256=args.calibration_sha,
        utc_anchor=forecast['forecast_utc'], queue_cutoff_utc=forecast['watchdog_cutoff_utc'],
        absolute_gpu_stop_utc=forecast['absolute_gpu_stop_utc'],
        ordered_admitted=phases, ordered_optional_for_conductor=optional,
        optional_after_operator_margin_s=forecast['available_seconds_after_admitted']
        -sum(job['projected_seconds_with_reserve'] for job in optional),
        optional_after_global_capacity_reserve_s=available*(1-reserve)-admitted_s-optional_s,
        local_vs_operator_arm_estimate_difference_s=discrepancy,
        teacher_open_calibration=pilot,
        teacher_scope='Three generated tokens per prompt for timing only. Full-token-cap p90 projections exceed 180 seconds in all domains; completed teacher quality and non-inferiority require separate evidence.',
    )
    run.atomic_row(args.output,result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--forecast',type=Path,required=True)
    cli.add_argument('--forecast-sha',required=True)
    cli.add_argument('--pilot',type=Path,required=True)
    cli.add_argument('--pilot-sha',required=True)
    cli.add_argument('--calibration',type=Path,required=True)
    cli.add_argument('--calibration-sha',required=True)
    cli.add_argument('--output',type=Path,required=True)
    main(cli.parse_args())
