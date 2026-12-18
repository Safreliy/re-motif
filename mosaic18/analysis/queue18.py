"""Build queue fragments. Operator chooses fragment after checking installed modules."""
import json
import sys


def train(name, variant, lr, steps=2048, ffn=None):
    args = ["-m", "mosaic18.train", "--variant", variant, "--seed", "180701",
            "--steps", str(steps), "--lr", str(lr), "--out", "runs/" + name]
    if ffn is not None:
        args.extend(["--ffn-lr", str(ffn)])
    return dict(id=name, args=args, gib=0.02)


def fragment(stage):
    models = [('n', 'narrow'), ('m', 'bank:matrix')]
    if stage == 'long':
        for prefix, variant in models:
            for tag, lr in [('05', .0005), ('075', .00075)]:
                yield train(prefix+tag, variant, lr, 8192)
        yield train('mg05', 'bank:matrix_gate', .0005, 8192)
    elif stage == 'width':
        for width in [768, 896, 640, 1024, 1536, 512]:
            yield train('w%dg05' % width, 'width_bank:w%d' % width, .0005)
    elif stage == 'lr':
        for tag, lr in [('05', .0005), ('075', .00075), ('025', .00025), ('1', .001)]:
            for prefix, variant in models:
                yield train(prefix+'p'+tag, variant, lr)
        for tag, lr in [('05', .0005), ('025', .00025)]:
            for prefix, variant in models:
                job = train(prefix+'f'+tag, variant, .00075, ffn=lr)
                if tag == '05':
                    job['args'].append('--probe-a')
                yield job
    elif stage == 'lower':
        # If both models prefer .0005 to .00075 over 8192 steps, omit the
        # unnecessary upper extension and use that time for matched FFN controls.
        for job in fragment('lr'):
            if job['id'] not in ('np1', 'mp1'):
                yield job
        for prefix, variant in models:
            yield train(prefix+'r05f025', variant, .0005, ffn=.00025)
    elif stage == 'abc':
        # Complete a 2x2 with w640g05 and w640_gate at fixed backbone LR.
        job = train('w640gatef025', 'width_bank:w640_gate', .0005, ffn=.00025)
        job['args'].extend(['--local-lr', '.00075'])
        yield job
        yield train('w640r05f025', 'width_bank:w640', .0005, ffn=.00025)
    elif stage == 'boundary':
        for prefix, variant in models:
            yield train(prefix+'p0125', variant, .000125)
    elif stage == 'midpoint':
        for prefix, variant in models:
            yield train(prefix+'p0375', variant, .000375)
    elif stage in ('640', '768', '896'):
        root = 'w' + stage
        for suffix in ['gate', 'b_diag', 'b_rank8', 'b_diag_out', 'untied']:
            name = root + '_' + suffix
            job = train(name, 'width_bank:' + name, .0005)
            if suffix != 'untied':
                job['args'].extend(['--local-lr', '.00075'])
            yield job
        for tag, lr in [('05', .0005), ('025', .00025)]:
            yield train(root+'f'+tag, 'width_bank:' + root, .00075, ffn=lr)
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    print(json.dumps(list(fragment(sys.argv[1])), indent=2))
