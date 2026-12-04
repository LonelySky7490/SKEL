"""Single experiment worker. Only this process imports CUDA for training."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import signal
import time
import traceback
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from .config import TrainConfig, canonical_hash
from .storage import atomic_json, read_json, lock_file, code_fingerprint
from .checkpoint import atomic_torch_save, load_checkpoint, rng_state, restore_rng
from .data import EventDataset, EpochSampler, stable_seed, ROOT
from .model import build_model, set_training, delta_state, load_delta, text_prototypes, EMA
from .losses import build_centers, all_losses
from .scoring import similarities, fusion_logits
from .metrics import evaluate_predictions


class StopRequest:
    def __init__(self):self.requested=False
    def handler(self,signum,frame):self.requested=True


def seed_everything(seed, deterministic=True):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=deterministic
    torch.use_deterministic_algorithms(deterministic)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)


def loader(dataset, batch_size, workers, seed, sampler=None):
    # DataLoader setup must not consume the model's global dropout RNG.
    gen=torch.Generator().manual_seed(seed)
    return DataLoader(dataset,batch_size=batch_size,sampler=sampler,shuffle=False,
                      num_workers=workers,pin_memory=torch.cuda.is_available(),generator=gen,
                      persistent_workers=False)


def autocast(device,cfg):
    if cfg.amp=='none':return nullcontext()
    if device.type!='cuda':raise ValueError('Production AMP modes require CUDA')
    return torch.autocast('cuda',dtype=torch.bfloat16 if cfg.amp=='bf16' else torch.float16)


@torch.no_grad()
def cluster_bank(model,tokens,cfg,device):
    if not cfg.cluster_enabled:return None
    model.eval()
    feats=model({'text':tokens})['text'].float()
    selected=feats[:-1] if cfg.exclude_background_cluster else feats
    if cfg.cluster_normalize:selected=F.normalize(selected,dim=-1)
    labels=KMeans(n_clusters=min(cfg.num_clusters,len(selected)),n_init=10,random_state=42).fit_predict(selected.cpu().numpy())
    bank=torch.full_like(feats,float('nan'))
    for label in sorted(set(labels)):
        ids=torch.tensor(np.flatnonzero(labels==label),device=device)
        center=selected[ids].mean(0)
        if cfg.cluster_normalize:center=F.normalize(center,dim=0)
        bank[ids]=center
    return bank


def lr_at(step,total,cfg):
    if cfg.scheduler=='constant':return cfg.lr
    warm=max(1,int(total*cfg.warmup_fraction))
    if step<warm:return cfg.lr*(step+1)/warm
    progress=(step-warm)/max(1,total-warm-1)
    return cfg.lr*(cfg.min_lr_ratio+(1-cfg.min_lr_ratio)*0.5*(1+math.cos(math.pi*progress)))


@torch.no_grad()
def evaluate(model,dataset,cfg,device,workers=0,cache=False):
    model.eval()
    tokens=dataset.text.to(device)
    enhanced,original=text_prototypes(model,tokens)
    pred,labels,groups,ids=[],[],[],[]
    arrays={name:[] for name in ('a','v','a0','v0')}
    cosine=(F.normalize(enhanced,dim=-1)*F.normalize(original,dim=-1)).sum(-1)
    for batch in loader(dataset,cfg.eval_batch_size,workers,stable_seed(cfg.seed,'eval')):
        inputs={k:batch[k].to(device) for k in ('audio','vision')}
        inputs['text']=tokens
        inputs['_cached_text']=enhanced
        with autocast(device,cfg):out=model(inputs)
        a,v=similarities(out['audio'],enhanced),similarities(out['vision'],enhanced)
        z=fusion_logits(a,v,cfg)
        if not torch.isfinite(z).all():raise FloatingPointError('Non-finite evaluation logits')
        pred.append(z.argmax(-1).cpu().numpy());labels.append(batch['labels'].numpy())
        groups.extend(batch['group']);ids.extend(batch['id'])
        if cache:
            for k,value in [('a',a),('v',v),('a0',similarities(out['audio'],original)),('v0',similarities(out['vision'],original))]:
                arrays[k].append(value.cpu().numpy())
    pred,labels=np.concatenate(pred),np.concatenate(labels)
    metrics,per_video=evaluate_predictions(pred,labels,groups,len(dataset.classes))
    result={'pred':pred,'labels':labels,'groups':np.asarray(groups),'ids':np.asarray(ids),'per_video':per_video}
    if cache:
        result.update({k:np.concatenate(v) for k,v in arrays.items()})
        result['prototype_cosine']=cosine.cpu().numpy()
    return metrics,result


def gradient_diagnostics(weighted,model):
    groups={'prompt':[], 'temporal':[]}
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        if 'manifold_adapter' in name:groups['prompt'].append(p)
        if 'temporal_av_layer' in name:groups['temporal'].append(p)
    out={}
    for key,loss in weighted.items():
        out[key]={}
        for group,params in groups.items():
            if params and loss.requires_grad:
                grad=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
                out[key][group]=float(sum(g.float().square().sum() for g in grad if g is not None).sqrt()) if any(g is not None for g in grad) else 0.0
            else:out[key][group]=0.0
    return out


def run_training(job_path,runtime_path,stop_after_steps=None):
    job,runtime=read_json(job_path),read_json(runtime_path)
    cfg=TrainConfig.from_dict(job['config'])
    output=Path(job['output']);output.mkdir(parents=True,exist_ok=True)
    code_hash=code_fingerprint(ROOT)
    if runtime.get('code_hash') and runtime['code_hash']!=code_hash:
        raise RuntimeError('Code changed after suite planning; start a new suite')
    identity=canonical_hash({'config':cfg.to_dict(),'code':code_hash,'assets':runtime.get('asset_hashes',{}),
                             'torch':torch.__version__,'numpy':np.__version__})
    stop=StopRequest()
    previous={sig:signal.signal(sig,stop.handler) for sig in (signal.SIGTERM,signal.SIGINT)}
    try:
        with lock_file(output/'worker.lock'):
            return _train_locked(job,cfg,runtime,output,identity,stop,stop_after_steps)
    finally:
        for sig,handler in previous.items():signal.signal(sig,handler)


def _train_locked(job,cfg,runtime,output,identity,stop,stop_after_steps):
    device=torch.device('cpu' if cfg.synthetic else 'cuda:0')
    workers=0 if cfg.synthetic else runtime.get('workers',4)
    torch.set_num_threads(runtime.get('cpu_threads',4))
    seed_everything(cfg.seed,runtime.get('deterministic',True))
    if cfg.synthetic:
        from .synthetic import SyntheticDataset,SyntheticModel
        train,val=SyntheticDataset('train',cfg),SyntheticDataset('val',cfg)
        model=SyntheticModel(cfg).to(device)
    else:
        if not torch.cuda.is_available():raise RuntimeError('A CUDA GPU is required; use --smoke only for synthetic testing')
        train,val=(EventDataset(runtime['data_root'],split,cfg) for split in ('train','val'))
        model=build_model(cfg,runtime['weights']).to(device)
    train_tokens=train.text.to(device)
    groups=[{'params':[],'weight_decay':cfg.weight_decay},{'params':[],'weight_decay':0.0}]
    for name,p in model.named_parameters():
        if p.requires_grad:groups[int(p.ndim<2 or name.endswith('bias'))]['params'].append(p)
    optimizer=(torch.optim.AdamW if cfg.optimizer=='adamw' else torch.optim.Adam)(groups,lr=cfg.lr)
    scaler=torch.cuda.amp.GradScaler(enabled=cfg.amp=='fp16')
    ema=EMA(model,cfg.ema_decay) if cfg.ema_decay else None
    total_steps=math.ceil(len(train)/cfg.batch_size)*cfg.epochs
    state={'epoch':0,'offset':0,'step':0,'best':-1.0,'history':[], 'elapsed':0.0,'samples_hash':train.indices_hash,'val_hash':val.indices_hash}
    bank=None
    checkpoint=load_checkpoint(output/'last.pt',identity)
    if checkpoint:
        load_delta(model,checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        # optimizer.load_state_dict follows parameter device in supported PyTorch versions.
        scaler.load_state_dict(checkpoint['scaler'])
        state=checkpoint['state']
        if state['samples_hash']!=train.indices_hash or state['val_hash']!=val.indices_hash:
            raise RuntimeError('Data subset changed; refusing resume')
        if checkpoint['scheduler']['total_steps']!=total_steps:raise RuntimeError('Training schedule changed')
        bank=checkpoint['bank'].to(device) if checkpoint['bank'] is not None else None
        if ema and checkpoint['ema']:ema.load_state_dict(checkpoint['ema'],device)
        restore_rng(checkpoint['rng'])
    if (output/'result.json').exists() and state['epoch']>=cfg.epochs:
        if read_json(output/'result.json')['identity']!=identity:raise RuntimeError('Completed result identity mismatch')
        return 0
    class_weights=train.class_weights().to(device) if cfg.class_weighting!='none' else None
    began=time.monotonic();carried=state['elapsed']
    def save():
        state['elapsed']=carried+time.monotonic()-began
        payload={'identity':identity,'config':cfg.to_dict(),'model':delta_state(model),
                 'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
                 'scheduler':{'total_steps':total_steps,'next_step':state['step']},
                 'ema':ema.state_dict() if ema else None,'rng':rng_state(),
                 'bank':bank.cpu() if bank is not None else None,'state':state}
        atomic_torch_save(output/'last.pt',payload,backup=True)
        atomic_json(output/'progress.json',{'status':'running','epoch':state['epoch'],'offset':state['offset'],
                    'step':state['step'],'total_steps':total_steps,'elapsed':state['elapsed'],'updated':time.time()})
    if checkpoint is None:save()
    while state['epoch']<cfg.epochs:
        epoch=state['epoch'];train.set_epoch(epoch);set_training(model,cfg)
        sampler=EpochSampler(len(train),cfg.seed,epoch,state['offset'])
        batches=loader(train,cfg.batch_size,workers,stable_seed(cfg.seed,epoch,'loader'),sampler)
        for batch in batches:
            if stop.requested:
                save();return 75
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:group['lr']=lr_at(state['step'],total_steps,cfg)
            labels=batch['labels'].to(device);categories=batch['category'].to(device)
            guides,centers,mask=build_centers(labels,bank,cfg)
            inputs={k:batch[k].to(device,non_blocking=True) for k in ('audio','vision')}
            inputs.update(text=train_tokens,**guides)
            with autocast(device,cfg):
                out=model(inputs)
                loss,parts,weighted,student_logits=all_losses(model,out,labels,categories,cfg,centers,mask,
                                              state['step']/max(total_steps-1,1),class_weights)
            if not torch.isfinite(loss):
                atomic_json(output/'nonfinite.json',{'step':state['step'],'ids':batch['id'],'losses':{k:str(float(v)) for k,v in parts.items()}})
                raise FloatingPointError('Non-finite loss; see nonfinite.json. Resume restores the preceding committed step.')
            diagnostic={}
            if state['step'] in (0,math.ceil(len(train)/cfg.batch_size)):
                diagnostic=gradient_diagnostics(weighted,model)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],cfg.clip_gradient,error_if_nonfinite=True)
            scaler.step(optimizer);scaler.update()
            if ema and state['step']>=int(total_steps*cfg.ema_start_fraction):ema.update(model)
            state['step']+=1;state['offset']+=len(labels)
            every=runtime.get('log_every',20)
            if state['step']%every==0 or diagnostic or state['offset']==len(train):
                record={'step':state['step'],'epoch':epoch,'losses':{k:float(v.detach()) for k,v in parts.items()},
                        'weighted':{k:float(v.detach()) for k,v in weighted.items()},'grad_norm':float(norm),
                        'clipped':float(norm)>cfg.clip_gradient,'lr':optimizer.param_groups[0]['lr'],
                        'grad_diagnostics':diagnostic,'student_acc':float((student_logits.argmax(-1)==labels).float().mean())}
                atomic_json(output/'steps'/f'{state["step"]:08d}.json',record)
                print(json.dumps({k:v for k,v in record.items() if k!='grad_diagnostics'}),flush=True)
            if state['step']%runtime.get('save_every',20)==0 or stop.requested or (stop_after_steps is not None and state['step']>=stop_after_steps):
                save()
            if stop.requested or (stop_after_steps is not None and state['step']>=stop_after_steps):return 75
        # Commit the end-of-epoch optimizer state before potentially expensive evaluation.
        save()
        variants=[('raw',nullcontext())]
        if ema and ema.updates:variants.append(('ema',ema.apply(model)))
        epoch_records={}
        for variant,context in variants:
            with context:
                metrics,_=evaluate(model,val,cfg,device,workers)
                epoch_records[variant]=metrics
                score=metrics['total']['avg']
                if score>state['best']:
                    state['best']=score
                    best={'identity':identity,'config':cfg.to_dict(),'model':delta_state(model),'epoch':epoch,
                          'step':state['step'],'variant':variant,'metrics':metrics}
                    atomic_torch_save(output/'best.pt',best)
                    atomic_json(output/'best.json',{k:v for k,v in best.items() if k!='model'})
        state['history'].append({'epoch':epoch,**epoch_records})
        atomic_json(output/'history.json',state['history'])
        bank=cluster_bank(model,train_tokens,cfg,device)
        state['epoch']+=1;state['offset']=0;save()
        if stop.requested:return 75
    best=torch.load(output/'best.pt',map_location='cpu',weights_only=False)
    result={'identity':identity,'id':job['id'],'config':cfg.to_dict(),'best_epoch':best['epoch'],
            'variant':best['variant'],'val':best['metrics'],'elapsed':state['elapsed'],
            'train_samples':len(train),'val_samples':len(val),'train_subset_hash':train.indices_hash,
            'val_subset_hash':val.indices_hash,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,
            'synthetic':cfg.synthetic}
    atomic_json(output/'result.json',result)
    atomic_json(output/'progress.json',{'status':'complete','step':state['step'],'total_steps':total_steps,'elapsed':state['elapsed']})
    return 0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--job',required=True);parser.add_argument('--runtime',required=True)
    parser.add_argument('--stop-after-steps',type=int)
    args=parser.parse_args()
    try:return run_training(args.job,args.runtime,args.stop_after_steps)
    except Exception:
        job=read_json(args.job)
        atomic_json(Path(job['output'])/'failure.json',{'error':traceback.format_exc(),'time':time.time()})
        raise


if __name__=='__main__':raise SystemExit(main())
