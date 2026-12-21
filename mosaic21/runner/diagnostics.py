"""Evaluate forced-choice logits and document NLL on a separate frozen manifest."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run


def evaluate(bench, model, head, tok, torch, task, sequence, eos):
    ids = torch.tensor([sequence], device='cuda')
    start = bench.now()
    hidden = model(input_ids=ids, use_cache=False).last_hidden_state
    if task['kind'] == 'B1':
        logits = head(hidden[:, -1])[0, [32, 33, 34, 35]].float().tolist()
        result = dict(logits=logits, pred=max(range(4), key=logits.__getitem__))
    elif task['kind'] == 'NLL':
        metrics = bench.score(head, hidden[0, :-1], ids)
        result = dict(nll_sum=metrics['nll'], targets=metrics['targets'])
    else:
        raise ValueError(f"unknown diagnostics kind: {task['kind']}")
    return dict(status='ok', elapsed_s=bench.now()-start, **result)


def main():
    if len(sys.argv) < 2:
        print('diagnostics.py --arm … --inputs … --binding-sha … --signatures-sha … --recipe … --recipe-sha … '
              '--manifest … --manifest-sha … --protocol-sha … --output …')
        raise SystemExit(2)
    sys.argv.insert(1, 'generate')
    opts = run.parse()
    import json
    manifest = json.loads(run.read_checked(opts.manifest, opts.manifest_sha))
    if manifest.get('purpose') != 'diagnostics' or manifest.get('diagnostics_sha256') != run.sha(Path(__file__)):
        raise ValueError('diagnostics manifest SHA')
    run.generate = evaluate
    run.main(opts)


if __name__ == '__main__':
    main()
