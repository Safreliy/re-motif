"""Cross-check CPU seal and GPU launch evidence against local XXI drafts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run

ROOT = Path(__file__).resolve().parents[1]
PHASES = ('full','subset','diagnostics')
ARM_ORDER = {
    'full': ('shared2001','dp6','frozen2001'),
    'subset': ('shared2001','dp6','frozen2001','private2001','owner2001','teacher'),
    'diagnostics': ('shared2001','dp6','frozen2001','teacher','shared2002','shared2003','private2001','owner2001'),
}
REMOTE = 'E:/MosaicXXI/'


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_phase(args, phase, protocol_sha, binding, coverage):
    if phase == 'diagnostics':
        draft = args.diagnostics_drafts/'diagnostics'
        references = args.diagnostics_references
    else:
        draft = args.drafts/phase
        references = args.references/phase/'references.jsonl'
    draft_meta = read(draft/'draft-binding.json')
    actual_path = args.delivery/phase/'manifest.json'
    manifest = read(actual_path)
    digest = run.sha(actual_path)
    check(all(manifest[key] == value for key,value in draft_meta.items()), f'draft metadata differs: {phase}')
    check(run.sha(draft/'prompt-draft.jsonl') == manifest['prompt_draft_sha256'], f'prompt draft SHA: {phase}')
    check(run.sha(references) == manifest['reference_sha256'], f'reference file SHA: {phase}')
    check(manifest['protocol_sha256'] == protocol_sha and manifest['task_timeout_seconds'] == 180
          and manifest['eos_ids'] == [248046,248044] and manifest['tokenizer_version'] == '0.23.3'
          and manifest['tokenizer_sha256'] == binding['tokenizer_sha256'], f'model protocol or tokenizer: {phase}')
    check(manifest['runner_sha256'] == run.sha(args.drafts/'run.py') == run.sha(ROOT/'runner/run.py')
          and manifest['scorer_sha256'] == run.sha(ROOT/'runner/score.py'), f'runner/scorer SHA: {phase}')
    check(tuple(manifest['arms']) == ARM_ORDER[phase], f'arm order: {phase}')
    for arm in manifest['arms']:
        name = ('dp6_dd5.json' if arm == 'dp6' else 'teacher-runtime.json' if arm == 'teacher'
                else 'dd5j16_'+arm[:-4]+'_'+arm[-4:]+'.json')
        check(manifest['arm_recipe_sha256'][arm] == run.sha(args.drafts/name), f'recipe SHA: {phase}/{arm}')
    draft_rows = run.jsonl((draft/'prompt-draft.jsonl').read_bytes())
    ref_rows = run.jsonl(references.read_bytes())
    ids = manifest['task_ids']
    check(len(ids) == len(set(ids)) and ids == [row['id'] for row in draft_rows] == [row['id'] for row in ref_rows]
          and len(ids) == len(manifest['token_sha256s'])
          and all(re.fullmatch('[a-f0-9]{64}', value) for value in manifest['token_sha256s']), f'IDs/tokens: {phase}')
    groups = Counter((row['domain'],row['source']) for row in draft_rows)
    check(len(groups) == (150 if phase == 'diagnostics' else 75)
          and set(groups.values()) == ({4} if phase == 'full' else {1}), f'source groups: {phase}')
    phase_coverage = coverage[phase]
    check(phase_coverage['manifest_sha256'] == digest and phase_coverage['prompt_sha256'] == manifest['prompt_sha256']
          and phase_coverage['tasks'] == len(ids), f'operator receipt: {phase}')
    check(tuple(sorted(phase_coverage['families_by_domain'].values())) == ((50,50,50) if phase == 'diagnostics' else (25,25,25)),
          f'operator family coverage: {phase}')
    if phase == 'diagnostics':
        for kind in ('NLL','B1'):
            for domain in ('documents','python','sql'):
                lengths = phase_coverage['lengths_by_kind'][kind][domain]
                check(lengths['count'] == 25 and manifest['count'][kind][domain] == 25, f'{kind} domain count: {domain}')
                if kind == 'NLL':
                    check(40 <= lengths['min'] <= lengths['max'] <= 256, f'NLL frozen token bounds: {domain}')
    return manifest


def verify_launch(args, tag, phase, arms, manifest, protocol_sha, post_score, launch_hashes):
    raw = args.delivery/f'run06-{tag}.json'
    path = args.delivery/f'run06-{tag}-launch.json'
    plan, launch = read(raw), read(path)
    check(launch['plan'] == plan and plan['kind'] == 'main' and launch['sealed_phase'] == phase
          and launch['protocol_sha256'] == plan['protocol_sha256'] == protocol_sha, f'launch plan: {tag}')
    execution = launch['execution']
    check(execution['batch'] == 1 and execution['task_timeout_seconds'] == 180
          and execution['tasks_per_arm'] == len(manifest['task_ids'])
          and '-IB' in execution['flags'] and execution['output_path_stable_on_retry'], f'launch mode: {tag}')
    actual_manifest = run.sha(args.delivery/phase/'manifest.json')
    check(launch['files'][REMOTE+'code/run06/'+phase+'/manifest.json'] == actual_manifest
          and launch['files'][REMOTE+manifest['prompt_file']] == manifest['prompt_sha256'], f'sealed runtime files: {tag}')
    scoring = launch['scoring']
    check(scoring['references_sha256'] == manifest['reference_sha256']
          and scoring['primary_scorer_sha256'] == run.sha(ROOT/'runner/score.py')
          and scoring['post_score_receipt_sha256'] == post_score
          and scoring['post_score_code_sha256'] == run.sha(ROOT/'runner/format_audit.py'), f'scoring SHA: {tag}')
    check(tuple(job['id'] for job in plan['jobs']) == arms, f'job roster: {tag}')
    banks = {}
    for job in plan['jobs']:
        arm = job['id']
        options = job['args']
        check(options[0] == 'generate' and len(options[1:])%2 == 0, f'job args: {tag}/{arm}')
        pairs = list(zip(options[1::2],options[2::2],strict=True))
        flags = dict(pairs)
        check(len(flags) == len(pairs) and flags['--arm'] == arm and flags['--workspace']+'/' == REMOTE
              and flags['--manifest-sha'] == actual_manifest and flags['--protocol-sha'] == protocol_sha
              and flags['--recipe-sha'] == manifest['arm_recipe_sha256'][arm]
              and flags['--output'] == f'{REMOTE}results/run06-{tag}/{arm}', f'job binding: {tag}/{arm}')
        check(job['sha256'] == manifest['runner_sha256'] == launch['files'][REMOTE+job['script']]
              and launch['files'][flags['--recipe']] == flags['--recipe-sha'], f'job code/recipe SHA: {tag}/{arm}')
        recipe = read(args.drafts/Path(flags['--recipe']).name)
        layer = recipe.get('layers',[])
        if arm == 'dp6':
            check(recipe['seed'] is None and not layer and recipe['profile'] == 'dd5', 'DP6 deterministic control')
        else:
            check(len(layer)==40 and recipe['seed']==2001 and recipe['profile']=='dd5', f'dd5 layer cohort: {arm}')
            check(all(launch['files']['E:/MosaicXX/'+item['path']] == item['sha256'] for item in layer),
                  f'layer bindings differ from immutable recipe: {arm}')
        banks[arm] = len(layer)
    launch_hashes[tag] = dict(launch_sha256=run.sha(path), plan_sha256=run.sha(raw), bank_bindings=banks)


def main(args):
    protocol_sha = run.sha(ROOT/'protocol.json')
    binding = read(args.drafts/'open-binding.json')
    coverage = read(args.delivery/'coverage-summary.json')
    manifests = {phase: verify_phase(args,phase,protocol_sha,binding,coverage) for phase in PHASES}
    full,subset = (manifests[phase] for phase in ('full','subset'))
    check(all(full[key][:75] == subset[key] for key in ('task_ids','token_sha256s'))
          and full['source_rows_sha256'] == subset['source_rows_sha256']
          and full['fixtures_sha256'] == subset['fixtures_sha256'], 'subset is not the identical sealed full prefix')
    post_score = run.sha(ROOT/'data/sealed-format-audit.json')
    post_binding = read(ROOT/'data/sealed-format-audit.json')
    check(post_binding['heldout_references_sha256'] == full['reference_sha256'], 'format diagnostic reference SHA')
    launch_hashes = {}
    for tag,phase,arms in (
        ('primary','full',('shared2001','dp6')),
        ('negative','full',('frozen2001',)),
        ('mechanism','subset',('private2001','owner2001')),
    ):
        verify_launch(args,tag,phase,arms,manifests[phase],protocol_sha,post_score,launch_hashes)
    scan = read(args.delivery/'diagnostics-dedup.json')
    replacement = read(ROOT/'data/sealed-diagnostics-v2.json')['replacement']
    check(scan['candidate_index_sha256'] == replacement['source_audit']['index_sha256']
          and scan['aggregate'] == {'checked_files':13,'flagged_historical_pairs':0,'rows':6309}
          and not scan['candidate_internal_flags'], 'diagnostics raw dedup evidence')
    result = dict(status='CPU seal cross-checked; Conductor admission pending',
                  protocol_sha256=protocol_sha, post_score_sha256=post_score,
                  coverages=coverage, launch=launch_hashes, subset_matches_full_first_tasks=75,
                  diagnostics_dedup_sha256=run.sha(args.delivery/'diagnostics-dedup.json'),
                  diagnostics_dedup_aggregate=scan['aggregate'],
                  tokenize_observation='Compare CPU seal token hashes and prompt-file receipts; no local re-tokenization.')
    run.atomic_row(args.output,result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--delivery',type=Path,required=True)
    cli.add_argument('--drafts',type=Path,required=True)
    cli.add_argument('--references',type=Path,required=True)
    cli.add_argument('--diagnostics-drafts',type=Path,required=True)
    cli.add_argument('--diagnostics-references',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    main(cli.parse_args())
