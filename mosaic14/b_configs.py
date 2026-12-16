"""Generate pilot and LR configurations for B."""
import json
from pathlib import Path

MODES = ('mixed', 'reverse', 'balanced', 'gelu', 'silu')
MODELS = {'b_'+mode: dict(kind='hetero', blocks=8, hidden=768, stage_skip=True,
                          stage_scale='dense', options={'hetero_mode':mode})
          for mode in MODES}


for mode in ('mixed', 'reverse'):
    MODELS['b_aligned_'+mode] = dict(MODELS['b_'+mode],
                                     options=dict(hetero_mode=mode, align_channels=True))


def config(name='b_mixed', seed=223, steps=512, lr=0.003):
    return dict(model=MODELS[name], seed=seed, steps=steps, batch=32, lr=lr,
                log_every=128, dev_docs=0, save=True, eval_every=512)


if __name__ == '__main__':
    root = Path(__file__).parent/'configs'
    root.mkdir(exist_ok=True)
    for name, cfg in [('pilot',config()), ('lr15',config(seed=197,steps=4096,lr=.0015)),
                      ('lr30',config(seed=197,steps=4096))]:
        (root/('b_'+name+'.json')).write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
