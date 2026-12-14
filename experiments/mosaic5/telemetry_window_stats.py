"""Report unrestricted search correctly for p12 routes frozen after step 120."""
from pathlib import Path
import os, json, sys
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import trainer
import model_search

original = model_search.stats
original_run = trainer.run


def window_stats(m, base):
    # Use a detached view in the reporting function only. No mutation of
    # the model or optimizer. The final flag describes step 160, not 1..120.
    assert not m.routes.requires_grad and m.routes.grad is None
    class SearchView:
        routes = m.routes.detach().requires_grad_(True)
        expansion, defs, bank = m.expansion, m.defs, m.bank
    result = original(SearchView(), base)
    assert result['choices'] == len(m.expansion)
    return result


def run(j, *args):
    model_search.stats = window_stats if j.get('finish') in ('last','modal') else original
    return original_run(j, *args)


if __name__ == '__main__':
    plan = Path(sys.argv[1])
    data = json.loads(plan.read_bytes())
    assert plan.name == 'p12.plan' and 'test_sha256' not in data
    assert all(j['neighborhood']=='full' and j['split']=='validation'
               and j['task'] in ('c10','c11') and j['probe'] for j in data['jobs'])
    trainer.run = run
    trainer.main(plan)
