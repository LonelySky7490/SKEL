"""Cache predictions for a *frozen* checkpoint; never selects models on Test."""
import argparse
import os
from pathlib import Path
import tempfile
import numpy as np
import torch
from .config import TrainConfig,canonical_hash
from .storage import read_json,atomic_json,lock_file,code_fingerprint
from .model import build_model,load_delta
from .data import EventDataset
from .trainer import evaluate,seed_everything


def cache_checkpoint(job_path,runtime_path,split):
    job,runtime=read_json(job_path),read_json(runtime_path)
    cfg=TrainConfig.from_dict(job['config'])
    if cfg.val_fraction!=1 or cfg.train_fraction!=1:raise ValueError('Final caches require full-data training and validation')
    out=Path(job['output']);checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    expected=canonical_hash({'config':cfg.to_dict(),'code':code_fingerprint(Path(__file__).resolve().parents[1]),
                             'assets':runtime.get('asset_hashes',{}),'torch':torch.__version__,'numpy':np.__version__})
    if checkpoint['identity']!=expected:raise RuntimeError('Checkpoint does not match evaluation code, data or configuration')
    device=torch.device('cpu' if cfg.synthetic else 'cuda:0')
    torch.set_num_threads(runtime.get('cpu_threads',4));seed_everything(cfg.seed)
    if cfg.synthetic:
        from .synthetic import SyntheticDataset,SyntheticModel
        model=SyntheticModel(cfg);dataset=SyntheticDataset(split,cfg)
    else:
        model=build_model(cfg,runtime['weights']);dataset=EventDataset(runtime['data_root'],split,cfg)
    model.to(device);load_delta(model,checkpoint['model'])
    metrics,cache=evaluate(model,dataset,cfg,device,0 if cfg.synthetic else runtime.get('workers',4),True)
    fd,path=tempfile.mkstemp(prefix=f'{split}_cache.',suffix='.npz',dir=out)
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez_compressed(f,**cache);f.flush();os.fsync(f.fileno())
        os.replace(path,out/f'{split}_cache.npz')
    finally:
        if os.path.exists(path):os.unlink(path)
    atomic_json(out/f'{split}_metrics.json',{'checkpoint_identity':checkpoint['identity'],'epoch':checkpoint['epoch'],
                'variant':checkpoint['variant'],'split':split,'metrics':metrics,'synthetic':cfg.synthetic})


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--runtime',required=True)
    p.add_argument('--split',choices=['val','test'],required=True)
    args=p.parse_args()
    job=read_json(args.job)
    if args.split=='test':
        suite=Path(args.job).resolve().parent.parent
        if job['id'] not in read_json(suite/'selection.json')['jobs'] or not (suite/'postprocess_frozen.json').exists():
            raise RuntimeError('Test evaluation requires frozen model and postprocessing selections')
    with lock_file(Path(job['output'])/(args.split+'.worker.lock')):
        cache_checkpoint(args.job,args.runtime,args.split)


if __name__=='__main__':main()
