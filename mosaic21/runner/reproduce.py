"""Recalculate XXI paired estimates from compact metrics and rebuild the offline report."""

import argparse
import json
from pathlib import Path
import random
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse
import replay_diagnostics
import replay_teacher_generation
import report
import run


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
QUALITY = DATA / 'quality'
PAIRS = {
    'run06-primary': ('full', 'shared2001', 'dp6'),
    'run06-shared-vs-frozen': ('full', 'shared2001', 'frozen2001'),
    'run06-frozen-vs-dp6': ('full', 'frozen2001', 'dp6'),
    'run06-subset-shared-vs-private2001': ('subset', 'shared2001', 'private2001'),
    'run06-subset-shared-vs-owner2001': ('subset', 'shared2001', 'owner2001'),
    'run06-subset-shared-vs-frozen2001': ('subset', 'shared2001', 'frozen2001'),
    'run06-subset-shared-vs-dp6': ('subset', 'shared2001', 'dp6'),
}
TEACHER_ANSWERS = {
    'run06-subset-shared2001-vs-teacher': ('subset', 'shared2001', 'teacher'),
    'run06-subset-dp6-vs-teacher': ('subset', 'dp6', 'teacher'),
}


def read(path):
    return json.loads(path.read_bytes())


def quality_inputs():
    replay = DATA / 'replay'
    outcomes = read(replay / 'quality-outcomes.json')
    full_path = replay / 'full-manifest.json'
    subset_path = replay / 'subset-manifest.json'
    full = read(full_path)
    subset = read(subset_path)
    for field in ('task_ids', 'token_sha256s'):
        if subset[field] != full[field][:75]:
            raise ValueError(f'cohort prefix: {field}')
    for arm in ('shared2001', 'dp6', 'frozen2001'):
        if outcomes['subset'][arm] != outcomes['full'][arm][:75]:
            raise ValueError(f'subset outcomes differ from original answers: {arm}')
    result = {}
    for cohort, path, manifest in (('full', full_path, full), ('subset', subset_path, subset)):
        sha = run.sha(path)
        if outcomes['manifests'][cohort] != sha:
            raise ValueError(f'quality seal: {cohort}')
        ids = manifest['task_ids']
        roster = list(zip(ids, manifest['token_sha256s'], outcomes['sources'][:len(ids)], strict=True))
        arms = {}
        for arm, scores in outcomes[cohort].items():
            rows = [dict(id=task, token_sha256=token_sha, domain=domain, source=source, arm=arm,
                         correct=correct, raw_sha256=raw_sha)
                    for (task, token_sha, (domain, source)), (correct, raw_sha) in zip(roster, scores, strict=True)]
            arms[arm] = dict(arm=arm, manifest_sha256=sha, expected=len(ids), missing=[], rows=rows)
        result[cohort] = (arms, manifest, sha)
    return result


def verify_quality(teacher_generation):
    cohorts = quality_inputs()
    pairs = {**PAIRS, **TEACHER_ANSWERS} if teacher_generation else PAIRS
    for name, (cohort, a, b) in pairs.items():
        arms, manifest, sha = cohorts[cohort]
        expected = read(QUALITY / f'{name}.json')
        if analyse.quality(arms[a], arms[b], manifest, sha) != expected:
            raise ValueError(f'paired quality does not reproduce: {name}')
    full, _, sha = cohorts['full']
    descriptive = read(QUALITY / 'run06-format.json')
    if (descriptive['manifest_sha256'] != sha
        or descriptive['primary_sha256'] != run.sha(QUALITY / 'run06-primary.json')):
        raise ValueError('format-to-primary binding')
    for model in descriptive['arms']:
        for score, first_line in zip(full[model['arm']]['rows'], model['rows'], strict=True):
            if (any(score[key] != first_line[key] for key in ('id', 'raw_sha256'))
                or score['correct'] != first_line['full_answer_correct']):
                raise ValueError('format-to-primary task binding')
    if teacher_generation:
        profiles, manifest, sha = cohorts['subset']
        teacher = read(teacher_generation)
        tasks = teacher['tasks']
        if (teacher['seal_sha256'] != sha or teacher['task_timeout_seconds'] != manifest['task_timeout_seconds']
            or replay_teacher_generation.timings(tasks) != teacher['total']):
            raise ValueError('teacher generation timing does not reproduce')
        for task, row in zip(tasks, profiles['teacher']['rows'], strict=True):
            if (task['id'], task['domain']) != (row['id'], row['domain']) or (task['status']=='timeout' and row['correct']):
                raise ValueError('teacher timing/outcome binding')
        for domain in analyse.DOMAINS:
            domain_tasks = [task for task in tasks if task['domain']==domain]
            if replay_teacher_generation.timings(domain_tasks) != teacher['domains'][domain]:
                raise ValueError(f'teacher timing does not reproduce for {domain}')


def verify_speed(path):
    speed = read(path)
    rng = random.Random(analyse.SEED)
    for context in speed['by_length']:
        blocks = context['raw_blocks']
        for key in ('decode_tps', 'ttft_s'):
            ratios = [row['medians']['shared2001'][key] / row['medians']['dp6'][key] - 1 for row in blocks]
            if ratios != [row['effects'][key] for row in blocks]:
                raise ValueError(f'within-source ratios differ at {context["length"]}/{key}')
            draws = [mean(rng.choices(ratios, k=len(ratios))) for _ in range(analyse.BOOTSTRAP)]
            effect = dict(change=mean(ratios), ci95=[analyse.percentile(draws, p) for p in (.025, .975)])
            if context['effects'][key] != effect:
                raise ValueError(f'paired speed does not reproduce at {context["length"]}/{key}')


def main(args):
    teacher_answers = QUALITY / 'run06-teacher-generation.json'
    teacher_answers = teacher_answers if teacher_answers.exists() else None
    verify_quality(teacher_answers)
    speed = DATA / 'speed' / 'run03-paired.json'
    verify_speed(speed)
    diagnostics = DATA / 'replay' / 'diagnostics'
    teacher_profile = diagnostics / 'teacher-binding.json'
    roster = replay_diagnostics.PAIRS + (replay_diagnostics.TEACHER_PAIRS if teacher_profile.exists() else ())
    pairs = [diagnostics / f'{a}-vs-{b}.json' for a,b in roster]
    replay_diagnostics.verify_compact(diagnostics, pairs)
    report.generate(argparse.Namespace(
        protocol=ROOT / 'protocol.json', quality=QUALITY / 'run06-primary.json', speed=speed,
        storage=DATA / 'speed' / 'run03-storage.json', schedule=DATA / 'sealed-schedule-receipt.json',
        pilot=DATA / 'open' / 'pilot-capacity.json', format_audit=QUALITY / 'run06-format.json',
        examples=None, primary_integrity=QUALITY / 'run06-primary-integrity.json',
        mechanism_integrity=QUALITY / 'run06-mechanism-integrity.json', details=DATA / 'report-decisions.json',
        teacher_profile=teacher_profile if teacher_profile.exists() else None,
        teacher_generation=teacher_answers,
        teacher_answer_pairs=[QUALITY / f'{name}.json' for name in TEACHER_ANSWERS] if teacher_answers else [],
        mechanism_pair=[QUALITY / f'{name}.json' for name in PAIRS if name != 'run06-primary'],
        diagnostics=pairs + args.diagnostics, output=args.output,
    ))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--diagnostics', type=Path, action='append', default=[])
    cli.add_argument('--output', type=Path, required=True)
    main(cli.parse_args())
