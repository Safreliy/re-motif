"""Recompute RUN-03 using its paired events and compact prefix-digest receipt."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acceptance
import run


def read(path):
    return json.loads(path.read_bytes())


def require(condition, label):
    if not condition:
        raise ValueError(label)


def telemetry(package, jobs):
    phases = read(package/'phase-telemetry.json')
    require(phases['n_jobs'] == len(jobs) == len(phases['jobs'])
            and {job['job'] for job in phases['jobs']} == jobs, 'phase telemetry jobs')
    by_phase = defaultdict(list)
    for job in phases['jobs']:
        index = {(entry['phase'], entry['context']):entry for entry in job['phases']}
        require(len(index) == len(job['phases']), 'duplicate telemetry phase')
        require({(phase,length) for phase in ('fixed_256','real_eos') for length in (256,2048,8192)}
                <= index.keys(), 'timed phase absent from telemetry summary')
        for (phase,length),entry in index.items():
            by_phase[(phase,length)].append(entry)
    fields = ('gpu_samples','wddm_samples','pdh_errors','sampled_gpu_energy_j','energy_covered_seconds','seconds')
    phase_coverage = [
        dict(phase=phase,context=length,jobs=len(entries),
             **{field:sum(entry[field] or 0 for entry in entries) for field in fields},
             max_gpu_sample_interval_s=max((entry['max_gpu_sample_interval_s'] or 0 for entry in entries),default=0),
             gpu_min_free_mib=min((entry['gpu_min_free_mib'] for entry in entries if entry['gpu_min_free_mib'] is not None),
                                  default=None),
             shared_peak_bytes=max((entry['shared_peak_bytes'] or 0 for entry in entries),default=0))
        for (phase,length),entries in by_phase.items()
    ]
    nvidia_samples = 0
    pdh_samples = 0
    free = []
    shared = []
    with gzip.open(package/'pid-telemetry.jsonl.gz','rt',encoding='utf-8-sig') as source:
        for line in source:
            entry = json.loads(line)
            require(entry['job'] in jobs, 'external telemetry contains a different job')
            gpu_fields = entry['nvidia_fields']
            if len(entry['nvidia']) == 1:
                parts = entry['nvidia'][0].split(',')
                require(len(parts)==len(gpu_fields), 'unexpected NVIDIA sample')
                data = dict(zip(gpu_fields,parts,strict=True))
                if data['free_mib'].strip() not in ('[N/A]','N/A'):
                    free.append(float(data['free_mib']))
                nvidia_samples += 1
            by_pid = defaultdict(int)
            if entry['wddm']:
                pdh_samples += 1
                for item in entry['wddm']:
                    if item['pid'] in entry['worker_pids'] and item['field']=='shared usage':
                        by_pid[item['pid']] += item['bytes']
            shared.extend(by_pid.values())
    return dict(raw_nvidia_samples=nvidia_samples, raw_pdh_samples=pdh_samples,
                raw_gpu_min_free_mib=min(free,default=None), raw_process_shared_peak_bytes=max(shared,default=None),
                by_phase=phase_coverage, windows=phases['timing'], power_scope=phases['power'])


def main(args):
    p = args.delivery
    summary = json.loads(run.read_checked(p/'summary.json',args.summary_sha))
    payload = summary['payload_sha256']
    bindings = {'events':'paired-events.jsonl','integrity':'integrity.json','prefixes':'prefix-sha.json',
                'receipts':'slot-receipts.json','telemetry':'phase-telemetry.json'}
    for key,name in bindings.items():
        require(run.sha(p/name)==payload[key],f'RUN-03 delivered SHA: {name}')
    require(run.sha(p/'pid-telemetry.jsonl.gz')==summary['telemetry']['compressed_sha256'],
            'compressed raw telemetry SHA')
    receipt = read(p/'prefix-sha.json')
    integrity = read(p/'integrity.json')
    slots = read(p/'slot-receipts.json')
    jobs = {row['job'] for row in slots}
    require(len(jobs)==len(slots)==integrity['checked']==integrity['expected']==12
            and not integrity['failed'] and all(row['rc']==0 for row in slots), 'non-complete RUN-03 queue')
    require(receipt['plan_sha256']==integrity['plan_sha256']==args.plan_sha,
            'compact prefix digest does not bind the historical token plan')
    per_prefix = receipt['per_prefix']
    require(len(per_prefix)==3 and len({c['source_sha256'] for c in per_prefix})==3
            and len({c['group'] for c in per_prefix})==3, 'expected three distinct whole sources')
    lengths = [256,2048,8192]
    require(all(set(c['length_token_sha256'])==set(map(str,lengths)) for c in per_prefix), 'prefix lengths')
    require([c['arms'] for c in per_prefix] == [
        ['shared2001','dp6','dp6','shared2001'],
        ['dp6','shared2001','shared2001','dp6'],
        ['shared2001','dp6','dp6','shared2001'],
    ], 'incorrect ABBA/BAAB order')
    order = [f'p{i}-s{j}-{arm}' for i,case in enumerate(per_prefix) for j,arm in enumerate(case['arms'])]
    require([row['job'] for row in sorted(slots,key=lambda row:row['utc'])] == order
            and [row['job'] for row in integrity['slots']] == order, 'actual queue order differs from frozen ABBA')
    result = acceptance.speed_events(dict(per_prefix=per_prefix,lengths=lengths,fixed_decode_steps=256),
                                     args.plan_sha,[p/'paired-events.jsonl'])

    labels = {row['job']:row['job'].rsplit('-',1)[-1] for row in slots}
    storage = defaultdict(list)
    assembly = defaultdict(list)
    signatures = set()
    kv = defaultdict(set)
    fixed_metrics = defaultdict(list)
    for row in run.jsonl((p/'paired-events.jsonl').read_bytes()):
        require(row['job'] in labels, 'local event does not match job receipt')
        arm = labels[row['job']]
        if row['event']=='loaded':
            storage[arm].append({k:row[k] for k in ('weight_storage','cuda_weights','routed','ple_cuda','ple_cpu_mmap')})
        elif row['event']=='assembly':
            require(row['profile']=='dd5' and row['bank_seed']==(2001 if arm=='shared2001' else None),
                    'model assembly, seed or profile differs')
            signatures.add(json.dumps(row['nonrouted'],sort_keys=True))
            assembly[arm].append(row['duration'])
        elif row['event']=='speed_row':
            key = str(row['prefix']['context']),arm
            kv[key].add(json.dumps(row['metrics']['kv'],sort_keys=True))
            fixed_metrics[key].append(row['metrics'])
    require(len(signatures)==1 and {len(values) for values in storage.values()}=={6}
            and {len(values) for values in assembly.values()}=={6}, 'assembly and nonrouted parity')
    require(all(len(values)==1 for values in kv.values()) and len(kv)==6, 'KV differs within arm/context')
    require(all(all(value==values[0] for value in values) and values[0]['ple_cpu_mmap']==0
                for values in storage.values()), 'placement or weight storage differs across repeats')
    descriptive = {}
    for (length,arm),values in fixed_metrics.items():
        names = ('decode_tps','prefill_s','ttft_s','p50_step_ms','p95_step_ms')
        require(len(values)==6, f'absolute timing sample count: {length}/{arm}')
        medians = {f'median_{name}':statistics.median(value[name] for value in values) for name in names}
        require(all(summary['contexts'][arm][length][name]==value for name,value in medians.items()),
                f'descriptive arm medians differ from the operator summary: {length}/{arm}')
        descriptive.setdefault(length,{})[arm]=medians
    measured = telemetry(p,jobs)
    result.update(
        residency_verified=False,
        inference_status='insufficient_for_practical_speed',
        observed_weight_storage={arm:values[0] for arm,values in storage.items()},
        fixed_descriptive_medians=descriptive,
        assembly_median_s={arm:statistics.median(values) for arm,values in assembly.items()},
        kv_cache_bytes={length:{arm:json.loads(next(iter(kv[(length,arm)]))) for arm in storage}
                        for length in map(str,lengths)},
        external_telemetry=measured,
        source_hashes={**payload,'summary':args.summary_sha,'raw_pdh_gzip':summary['telemetry']['compressed_sha256']},
        scope='Three source blocks per context; process WDDM snapshots and sampled use do not establish physical residency.',
    )
    run.atomic_row(args.output,result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--delivery',type=Path,required=True)
    cli.add_argument('--summary-sha',required=True)
    cli.add_argument('--plan-sha',required=True)
    cli.add_argument('--output',type=Path,required=True)
    main(cli.parse_args())
