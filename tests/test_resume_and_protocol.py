import copy
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from skel_exp.catalog import CORE,SECONDARY,initial_candidates
from skel_exp.config import TrainConfig,canonical_hash
from skel_exp.storage import atomic_json
from skel_exp.trainer import run_training
from skel_exp.metrics import evaluate_predictions
from skel_exp.checkpoint import atomic_torch_save,load_checkpoint


def test_catalog_covers_every_core_single_and_exact_pair():
    rows=initial_candidates(TrainConfig().to_dict())
    factor_sets={tuple(sorted(r['factors'])) for r in rows}
    for k in CORE:assert (k,) in factor_sets
    for pair in combinations(CORE,2):assert tuple(sorted(pair)) in factor_sets
    assert tuple(sorted(CORE)) in factor_sets
    for k in CORE:assert tuple(sorted(set(CORE)-{k})) in factor_sets
    for k in SECONDARY:assert (k,) in factor_sets
    full=initial_candidates(TrainConfig().to_dict(),'full')
    core_sets={tuple(sorted(r['factors'])) for r in full if all(k in CORE for k in r['factors'])}
    assert len(core_sets)==2**len(CORE)


def test_bad_configuration_does_not_silently_pass():
    with pytest.raises(ValueError):TrainConfig.from_dict({'temprature':.1})
    with pytest.raises(ValueError):TrainConfig(center_query_mask=True).validate()
    with pytest.raises(ValueError):TrainConfig(temperature=0).validate()


def write_job(directory,cfg):
    directory.mkdir(parents=True,exist_ok=True)
    atomic_json(directory/'job.json',{'id':directory.name,'config':cfg.to_dict(),'output':str(directory/'run')})
    atomic_json(directory/'runtime.json',{'cpu_threads':1,'workers':0,'log_every':20,'save_every':2})
    return directory/'job.json',directory/'runtime.json'


def compare_state(a,b):
    if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:compare_state(a[key],b[key])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare_state(x,y)
    else:assert a==b


def test_mid_epoch_resume_matches_uninterrupted_parameters_optimizer_rng_and_metrics(tmp_path):
    cfg=TrainConfig(synthetic=True,epochs=3,batch_size=5,eval_batch_size=5,synthetic_samples=12,
                    fusion='rectified',logit_mode='temperature',student_ce_weight=.5,
                    center_feature='student',center_key_mask=True,aux_weight=1.,ema_decay=.9,scheduler='cosine')
    ja,ra=write_job(tmp_path/'continuous',cfg);jb,rb=write_job(tmp_path/'resumed',cfg)
    assert run_training(ja,ra)==0
    # Stop inside epoch 2, after center-bank activation and EMA updates.
    assert run_training(jb,rb,stop_after_steps=4)==75
    assert run_training(jb,rb)==0
    a=torch.load(tmp_path/'continuous/run/last.pt',weights_only=False)
    b=torch.load(tmp_path/'resumed/run/last.pt',weights_only=False)
    for key in ('model','optimizer','scaler','scheduler','ema','rng','bank'):
        compare_state(a[key],b[key])
    assert a['state']['history']==b['state']['history']
    assert a['state']['step']==b['state']['step']==9


def test_atomic_checkpoint_fallback_and_identity_guard(tmp_path):
    p=tmp_path/'last.pt'
    atomic_torch_save(p,{'identity':'ok','step':1},backup=True)
    atomic_torch_save(p,{'identity':'ok','step':2},backup=True)
    p.write_bytes(b'incomplete file')
    assert load_checkpoint(p,'ok')['step']==1
    with pytest.raises(RuntimeError,match='identity mismatch'):load_checkpoint(p,'different')


def test_metric_weighting_is_independent_of_batch_partition():
    labels=np.full((5,10),3,dtype=int);labels[:,2:5]=1
    pred=labels.copy();pred[-1]=0
    groups=['close','open','close','open','close']
    whole,_=evaluate_predictions(pred,labels,groups,4)
    left,_=evaluate_predictions(pred[:4],labels[:4],groups[:4],4)
    right,_=evaluate_predictions(pred[4:],labels[4:],groups[4:],4)
    for key in ('acc','seg','eve','avg'):
        assert whole['total'][key]==pytest.approx((4*left['total'][key]+right['total'][key])/5)


def test_mean_fusion_can_enter_joint_secondary_experiments():
    from skel_exp.catalog import interaction_candidates
    base=TrainConfig().to_dict()
    rows=initial_candidates(base)
    chosen=next(r for r in rows if r['factors']==['mean_fusion'])
    secondary=next(r for r in rows if r['factors']==['S1_cosine_kd'])
    joint=interaction_candidates(base,[chosen,secondary],1,1)
    assert any(r['config']['fusion']=='mean' and r['config']['kd_type']=='cosine' for r in joint)
    full=initial_candidates(base,'full')
    # Different hypotheses with the same effective setting retain both memberships.
    assert any(set(r['factors'])=={'S4_aux_encoded'} for r in full)
    assert any(set(r['factors'])=={'S4_aux_encoded','C8_prompt_axis'} for r in full)
