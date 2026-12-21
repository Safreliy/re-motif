"""Reconcile on-disk input sizes and logical CUDA tensors for RUN-03."""

import argparse
import json
from math import prod
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run


def require(condition, label):
    if not condition:
        raise ValueError(label)


def main(args):
    ledger = json.loads(run.read_checked(args.ledger,args.ledger_sha))
    speed = json.loads(run.read_checked(args.speed,args.speed_sha))
    integrity = json.loads((args.delivery/'integrity.json').read_bytes())
    runtime = json.loads((args.delivery/'runtime-verified.json').read_bytes())
    require(run.sha(args.delivery/'integrity.json')==speed['source_hashes']['integrity']
            and run.sha(args.delivery/'paired-events.jsonl')==speed['source_hashes']['events']
            and ledger['source_hybrid_trace_sha256'] in {row['journal_sha256'] for row in integrity['slots']}
            and ledger['source_manifest_sha256']==runtime['manifest_sha256'],
            'storage ledger differs from RUN-03 evidence')
    physical = ledger['physical']
    banks = physical['shared_bank_files']
    metadata = physical['teacher_metadata_files']
    recipes = physical['recipes']
    assembly = physical['common_assembly_files']
    paths = [entry['path'] for entry in banks+metadata+recipes+assembly]
    require(len(paths)==len(set(paths)), 'assembly inputs double-counted')
    require(physical['shared_bank_files_count']==len(banks)==40
            and {entry['layer'] for entry in banks}==set(range(40)), 'bank file layer accounting')
    disk_banks = sum(row['file_bytes'] for row in banks)
    meta_bytes = sum(row['bytes'] for row in metadata)
    config_bytes = sum(row['bytes'] for row in recipes)
    assembly_bytes = sum(row['bytes'] for row in assembly)
    require(physical['teacher_shards_count']==33 and physical['teacher_model_folder_bytes']
            == physical['teacher_shards_bytes']+meta_bytes, 'teacher folder accounting')
    require(physical['shared_bank_files_bytes']==disk_banks and physical['distinct_pair_assembly_files_bytes']
            == physical['teacher_model_folder_bytes']+disk_banks+config_bytes+assembly_bytes,
            'distinct assembly bytes accounting')
    entries = run.jsonl((args.delivery/'paired-events.jsonl').read_bytes())
    require({row['sha256'] for row in recipes}
            == {event['recipe_sha'] for event in entries if event['event']=='assembly'},
            'recipe byte inventory does not correspond to measured profiles')
    logical = ledger['logical']
    dtype_bytes = {'torch.bfloat16':2, 'torch.int64':8}
    per_layer = logical['per_layer_bank_tensors']
    total = {name:40*check['bytes'] for name,check in per_layer.items()}
    require(all(prod(check['shape'])*dtype_bytes[check['dtype']]==check['bytes']
                for check in per_layer.values()), 'bank tensor shape and byte count')
    require(total==logical['total_bank_bytes_40'] and sum(total.values())==logical['total_bank_cuda_bytes']
            ==sum(row['logical_bank_bytes'] for row in banks), 'logical bank bytes across layers')
    for arm, expected in speed['observed_weight_storage'].items():
        measured = logical['runtime'][arm]
        require(all(measured[key]==value for key,value in expected.items()),f'CUDA tensor payload: {arm}')
        require(measured['routed']+measured['ple_cuda']+measured['other_cuda_weights']==measured['cuda_weights'],
                f'CUDA tensor partition: {arm}')
    require(logical['runtime']['shared2001']['routed']-sum(total.values())==logical['shared_routed_without_bank_bytes'],
            'shared routing payload without bank')
    result = dict(
        ledger_sha256=args.ledger_sha,speed_sha256=args.speed_sha,
        on_disk=dict(teacher_shards_count=physical['teacher_shards_count'],
                     teacher_shards_bytes=physical['teacher_shards_bytes'], metadata_bytes=meta_bytes,
                     teacher_model_folder_bytes=physical['teacher_model_folder_bytes'], shared_bank_files=len(banks),
                     shared_bank_file_bytes=disk_banks, recipes_bytes=config_bytes, assembly_aux_bytes=assembly_bytes,
                     distinct_pair_assembly_files_bytes=physical['distinct_pair_assembly_files_bytes']),
        logical_bank_cuda_bytes=sum(total.values()), bank_components_bytes=total,cuda_profiles=logical['runtime'],
        caveat='Operator file lengths for 33 shared shards; aggregate checked against named metadata and inputs. Logical CUDA tensor bytes are separate from physical residency.',
    )
    run.atomic_row(args.output,result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ledger',type=Path,required=True)
    cli.add_argument('--ledger-sha',required=True)
    cli.add_argument('--speed',type=Path,required=True)
    cli.add_argument('--speed-sha',required=True)
    cli.add_argument('--delivery',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    main(cli.parse_args())
