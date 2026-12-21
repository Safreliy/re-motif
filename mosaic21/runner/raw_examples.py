"""Select reproducible response examples for the post-score format description."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run


def main(args):
    scored = json.loads(run.read_checked(args.format,args.format_sha))
    by_arm = {arm['arm']:arm['rows'] for arm in scored['arms']}
    a,b = ('shared2001','dp6')
    if set(by_arm)!={a,b} or any(len(rows)!=300 for rows in by_arm.values()):
        raise ValueError('examples require both full official arms')
    tests = (
        ('sql','Запрос и продолжение ответа',
         lambda x,y: x['full_answer_correct']==1 and y['full_answer_correct']==0 and y['first_line_correct']==1),
        ('sql','Многострочный SQL',
         lambda x,y: x['full_answer_correct']==1 and x['first_line_correct']==0),
        ('python','Литерал и пояснение модели',
         lambda x,y: x['full_answer_correct']==1 and y['full_answer_correct']==0 and y['first_line_correct']==1),
        ('documents','Краткое значение и продолжение',
         lambda x,y: not x['full_answer_correct'] and not y['full_answer_correct']
         and x['first_line_correct']==y['first_line_correct']==1),
    )
    pairs = list(zip(by_arm[a],by_arm[b],strict=True))
    output, chosen = [], set()
    for domain,label,qualifies in tests:
        for index,(left,right) in enumerate(pairs):
            if (left['id'],left['domain'])!=(right['id'],right['domain']):
                raise ValueError('unaligned rows in descriptive format audit')
            if index in chosen or left['domain']!=domain or not qualifies(left,right):
                continue
            answers = []
            for root,arm,metric in zip((args.raw_a,args.raw_b),(a,b),(left,right),strict=True):
                path = root/f'task-{index:05}.json'
                row = json.loads(run.read_checked(path,metric['raw_sha256']))
                if row['id']!=metric['id'] or row['arm']!=arm:
                    raise ValueError('example differs from its outcome')
                answers.append(dict(arm=arm,text=row['text'],stop=row['stop'],
                                    output_tokens=len(row['output_ids']),full_score=metric['full_answer_correct'],
                                    first_line_score=metric['first_line_correct'],raw_sha256=metric['raw_sha256']))
            output.append(dict(id=left['id'],domain=domain,label=label,answers=answers))
            chosen.add(index)
            break
    run.atomic_row(args.output,dict(format_sha256=args.format_sha, examples=output,
                                   selection='First matching unused task in manifest order for each format case.'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--format',type=Path,required=True)
    cli.add_argument('--format-sha',required=True)
    cli.add_argument('--raw-a',type=Path,required=True)
    cli.add_argument('--raw-b',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    main(cli.parse_args())
