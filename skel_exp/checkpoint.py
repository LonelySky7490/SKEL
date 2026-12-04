"""Complete stochastic training state, atomic writes and one-generation fallback."""
import os
import random
import tempfile
from pathlib import Path
import numpy as np
import torch


def rng_state():
    return {'python':random.getstate(), 'numpy':np.random.get_state(), 'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def atomic_torch_save(path, state, backup=False):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp = tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            torch.save(state,f)
            f.flush()
            os.fsync(f.fileno())
        if backup and path.exists():
            os.replace(path,path.with_suffix('.prev.pt'))
        os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)


def load_checkpoint(path, identity, allow_backup=True):
    path=Path(path)
    choices=[path,path.with_suffix('.prev.pt')] if allow_backup else [path]
    errors=[]
    for p in choices:
        if not p.exists():continue
        try:
            state=torch.load(p,map_location='cpu',weights_only=False)
        except Exception as exc:
            errors.append(f'{p}: {exc}')
            continue
        if state.get('identity') != identity:
            raise RuntimeError(f'Resume identity mismatch for {p}; use a new output directory. Do not mix code, data or configs.')
        if p != path:print(f'WARNING: recovered previous committed checkpoint {p}',flush=True)
        return state
    if errors:raise RuntimeError('Cannot recover checkpoint: '+'; '.join(errors))
    return None
