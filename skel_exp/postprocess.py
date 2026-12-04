"""Exhaustive small postprocessing grid, selected exclusively on validation."""
import argparse
import signal
import os
import tempfile
from itertools import product
from pathlib import Path
import numpy as np
import torch
from .config import TrainConfig,canonical_hash
from .storage import read_json,atomic_json,lock_file
from .scoring import blend_similarities,fusion_logits,smooth_and_bias
from .metrics import evaluate_predictions


def cache_metrics(cache,cfg,parameters):
    a=torch.from_numpy(cache['a']);v=torch.from_numpy(cache['v'])
    rho=parameters['text_blend']
    if rho:
        cosine=torch.from_numpy(cache['prototype_cosine'])
        a=blend_similarities(a,torch.from_numpy(cache['a0']),cosine,rho)
        v=blend_similarities(v,torch.from_numpy(cache['v0']),cosine,rho)
    z=smooth_and_bias(fusion_logits(a,v,cfg),parameters['smoothing'],parameters['background_bias'])
    pred=z.argmax(-1).numpy()
    metrics,per_video=evaluate_predictions(pred,cache['labels'],cache['groups'],a.size(-1))
    return metrics,per_video,pred


def select_on_validation(job_path,stop=None):
    job=read_json(job_path);out=Path(job['output']);cfg=TrainConfig.from_dict(job['config'])
    cache=dict(np.load(out/'val_cache.npz',allow_pickle=False))
    # Min-max scores need a bias in their own units. No hidden change of logit scale.
    biases=[-1.0,-0.5,0,0.5,1.0] if cfg.logit_mode=='temperature' else [-0.1,-0.05,0,0.05,0.1]
    progress_path=out/'postprocess_progress.json'
    best=read_json(out/'best.json')
    progress=read_json(progress_path) if progress_path.exists() else {'checkpoint':best,'rows':[]}
    if progress['checkpoint']!=best:raise RuntimeError('Postprocess checkpoint changed')
    rows=progress['rows'];done={canonical_hash(r['parameters']) for r in rows}
    for bias,eta,rho in product(biases,[0,0.1,0.2],[0,0.1,0.2,0.3]):
        params={'background_bias':bias,'smoothing':eta,'text_blend':rho}
        if stop is not None and stop():return None
        if canonical_hash(params) in done:continue
        metrics,_,_=cache_metrics(cache,cfg,params)
        rows.append({'parameters':params,'val':metrics})
        atomic_json(progress_path,{'checkpoint':best,'rows':rows})
    # Exact ties prefer fewer/smaller adjustments, then canonical deterministic order.
    rows.sort(key=lambda r:(-r['val']['total']['avg'],sum(abs(v) for v in r['parameters'].values()),canonical_hash(r['parameters'])))
    selection={'selection_split':'val','checkpoint':read_json(out/'best.json'),'chosen':rows[0],'grid':rows}
    atomic_json(out/'postprocess_selection.json',selection)
    return selection


def test_selected(job_path):
    job=read_json(job_path);out=Path(job['output']);cfg=TrainConfig.from_dict(job['config'])
    selection=read_json(out/'postprocess_selection.json')
    cache=dict(np.load(out/'test_cache.npz',allow_pickle=False))
    metrics,per_video,pred=cache_metrics(cache,cfg,selection['chosen']['parameters'])
    fd,path=tempfile.mkstemp(prefix='test_predictions.',suffix='.npz',dir=out)
    try:
        with os.fdopen(fd,'wb') as stream:
            np.savez_compressed(stream,pred=pred,labels=cache['labels'],ids=cache['ids'],groups=cache['groups'],per_video=per_video)
            stream.flush();os.fsync(stream.fileno())
        os.replace(path,out/'test_predictions.npz')
    finally:
        if os.path.exists(path):os.unlink(path)
    atomic_json(out/'test_postprocessed.json',{'selection_split':'val','checkpoint':read_json(out/'best.json'),'parameters':selection['chosen']['parameters'],'test':metrics})
    return metrics


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--mode',choices=['select','test'],required=True)
    args=p.parse_args();torch.set_num_threads(2)
    job=read_json(args.job);kind='postprocess' if args.mode=='select' else 'test_postprocessed'
    stop=[False]
    def handler(signum,frame):stop[0]=True
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,handler)
    with lock_file(Path(job['output'])/(kind+'.worker.lock')):
        if args.mode=='select':
            result=select_on_validation(args.job,lambda:stop[0])
            return 75 if result is None else 0
        test_selected(args.job)
        return 0


if __name__=='__main__':raise SystemExit(main())
