"""Small immutable task records. Never retain feature maps or examples."""
from contextlib import contextmanager
import torch


def selected(model, mode):
    if mode not in ('bn','norm','bank','filters'):
        raise ValueError(mode)
    for key,value in model.state_dict(keep_vars=True).items():
        if key=='bank' and mode in ('bank','filters'):
            yield key,value
        if mode!='filters' and key.startswith(('patch.1.', 'mix.')) and (
            key.startswith('patch.1.') or key.split('.')[2]=='1'
        ):
            if key.endswith(('running_mean','running_var')) or (
                mode in ('norm','bank') and key.endswith(('weight','bias'))
            ):
                yield key,value


def capture(model, mode):
    return {k:v.detach().to('cpu',copy=True) for k,v in selected(model,mode)}


def seal(model, task_id, mode='bn'):
    """After adaptation. Version each task at most once, bounded by task cap."""
    name = str(task_id)
    if name not in model.tasks or name in model.versions:
        raise ValueError(name)
    if name != next(reversed(model.tasks)) or model._pending is not None:
        raise ValueError('only seal the committed current task')
    model.versions[name] = dict(mode=mode,state=capture(model,mode))


@contextmanager
def substitute(model, version):
    """Eval-only substitution. Restore even after exceptions inside evaluation."""
    if model.training:
        raise ValueError('substitution requires eval')
    live = dict(selected(model,version['mode']))
    if set(live)!=set(version['state']):
        raise ValueError('incomplete version')
    with torch.no_grad():
        saved = {key:v.clone() for key,v in live.items()}
        try:
            for k,v in live.items():
                v.copy_(version['state'][k])
            yield model
        finally:
            for k,v in live.items():
                v.copy_(saved[k])


@contextmanager
def recall(model, task_id):
    name = str(task_id)
    if name not in model.tasks:
        raise ValueError(name)
    if name in model.versions:
        with substitute(model,model.versions[name]):
            yield model
    else:
        yield model


@torch.no_grad()
def bootstrap_bn(model):
    """Initialize a new adaptation with source moments, retaining learned weights.

    Invoke before add_task, including on the source-to-first-task transition.
    The one retained source version is charged to the rolling archive.
    """
    if 'source' not in model.versions:
        if list(model.tasks)!=['source']:
            raise ValueError('source BN must be captured before the first adaptation')
        seal(model,'source','bn')
    src = model.versions['source']
    if src['mode']!='bn':
        raise ValueError('source BN only')
    for k,v in selected(model,'bn'):
        v.copy_(src['state'][k])
    return model
