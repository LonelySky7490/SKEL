import importlib.util
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
from skel_exp.config import TrainConfig
from skel_exp.model import build_model,set_training
from skel_exp.scoring import fusion_logits,blend_similarities
from skel_exp.losses import all_losses

torch.set_num_threads(1)


def inputs(classes=5):
    text=torch.zeros(classes,77,dtype=torch.long)
    text[:,0]=49406;text[:,1]=torch.arange(classes)+12;text[:,2]=49407
    return {'text':text,'vision':torch.randn(1,10,3,224,224),'audio':torch.randn(1,10,1,128,204)}


def tiny_original():
    path=Path(__file__).resolve().parents[1]/'legacy/imagebind_model_original.py'
    spec=importlib.util.spec_from_file_location('skel_original',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    kwargs=dict(tattn_flag=True,feat_dim=32,out_embed_dim=32,hid_dim=16,d_ff=32,
                manifold_align_flag=True,manifold_token_num=4,use_cluster_module=True,
                use_adj_in_attn=False,use_mask_in_attn=False,win_size=5)
    for modality in ('vision','audio','text','depth','thermal','imu'):
        kwargs.update({f'{modality}_embed_dim':32,f'{modality}_num_blocks':1,f'{modality}_num_heads':4})
    return mod.ImageBindModel(**kwargs)


def test_default_model_preserves_original_forward():
    torch.manual_seed(7)
    new=build_model(TrainConfig(),tiny=True)
    original=tiny_original();original.load_state_dict(new.state_dict(),strict=False)
    x=inputs();new.train();original.train()
    torch.manual_seed(99);a=new(x)
    torch.manual_seed(99);b=original(x)
    for key in ('vision','audio','text','aux_loss','prompts_proj','vision_student','audio_student'):
        torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)


def test_prompt_axis_and_padding_mask_and_frozen_gradient():
    cfg=TrainConfig(prompt_layout_fix=True,prompt_padding_mask=True)
    m=build_model(cfg,tiny=True);x=inputs();out=m(x)
    assert out['prompts_proj'].shape==(5,4,32)
    assert all(not p.requires_grad for p in m.modality_trunks.parameters())
    out['prompts_proj'].square().sum(-1)[0,0].backward()
    # Use a nonconstant scalar for a meaningful prompt-gradient check.
    m.zero_grad();out=m(x);out['prompts_proj'][0,0,0].backward()
    assert m.manifold_adapter.visual_head[0].weight.grad.norm()>0
    assert all(p.grad is None for p in m.modality_trunks.parameters())
    adapter=m.manifold_adapter.eval()
    tokens=torch.randn(77,5,32);ends=torch.tensor([2,3,4,5,6])
    altered=tokens.clone()
    for c,end in enumerate(ends):altered[end+1:,c,:]=100*torch.randn_like(altered[end+1:,c,:])
    torch.testing.assert_close(adapter(tokens,ends),adapter(altered,ends),rtol=0,atol=0)


def test_center_mask_all_dropped_is_identity_even_with_biases():
    cfg=TrainConfig(center_key_mask=True,prompt_layout_fix=True,center_feature='student')
    m=build_model(cfg,tiny=True).train();x=inputs()
    with torch.no_grad():
        m.cross_attn.out_proj.bias.fill_(1)
        m.audio_cross_attn.out_proj.bias.fill_(1)
        m.cluster_proj[-1].bias.fill_(2)
    x.update(raw_guide_centers=torch.zeros(1,10,32),raw_audio_guide_centers=torch.zeros(1,10,32),
             valid_centers_v=torch.zeros(1,10,dtype=torch.bool),valid_centers_a=torch.zeros(1,10,dtype=torch.bool),
             foreground_mask=torch.ones(1,10,dtype=torch.bool))
    out=m(x)
    torch.testing.assert_close(out['vision'],out['vision_student'],rtol=0,atol=0)
    torch.testing.assert_close(out['audio'],out['audio_student'],rtol=0,atol=0)
    assert torch.isfinite(out['vision']).all()


def test_center_loss_reaches_student_and_disabling_cluster_works():
    cfg=TrainConfig(center_feature='student',prompt_layout_fix=True,fusion='rectified',logit_mode='temperature')
    m=build_model(cfg,tiny=True);x=inputs();out=m(x)
    labels=torch.tensor([[4,4,1,1,1,1,1,4,4,4]])
    _,parts,_,_=all_losses(m,out,labels,torch.tensor([1]),cfg,torch.randn(1,10,32),labels!=4)
    parts['center'].backward()
    assert m.temporal_av_layer.v_sa_blocks[0].self_attn.q.weight.grad.norm()>0
    cfg=TrainConfig(cluster_enabled=False,pse_enabled=False,fusion='rectified',logit_mode='temperature')
    m=build_model(cfg,tiny=True);out=m(x)
    loss,parts,_,_=all_losses(m,out,labels,torch.tensor([1]),cfg)
    loss.backward();assert parts['kd'].item()==0


def test_rectified_fusion_gradients_and_blending_equivalence():
    cfg=TrainConfig(fusion='rectified',logit_mode='temperature',temperature=1)
    a=torch.tensor([[[-.4,.1,0.,1e-9]]],requires_grad=True)
    v=torch.tensor([[[-.3,.1,0.,1e-9]]],requires_grad=True)
    z=fusion_logits(a,v,cfg);assert z[0,0,0]<z[0,0,1]
    z.sum().backward();assert torch.isfinite(a.grad).all()
    x=F.normalize(torch.randn(2,10,16),dim=-1)
    p,q=F.normalize(torch.randn(5,16),dim=-1),F.normalize(torch.randn(5,16),dim=-1)
    rho=.3
    actual=blend_similarities(x@p.T,x@q.T,(p*q).sum(-1),rho)
    expected=x@F.normalize((1-rho)*p+rho*q,dim=-1).T
    torch.testing.assert_close(actual,expected)


def test_eval_cache_matches_uncached_student():
    m=build_model(TrainConfig(prompt_layout_fix=True),tiny=True).eval();x=inputs()
    with torch.no_grad():
        direct=m(x)
        cached=m({**x,'_cached_text':direct['text']})
    for key in ('vision','audio','text'):torch.testing.assert_close(direct[key],cached[key],rtol=0,atol=0)


def test_all_compatible_core_and_secondary_model_paths_have_finite_gradients():
    from skel_exp.catalog import CORE,SECONDARY,merged_factors
    from skel_exp.losses import build_centers
    changes={**merged_factors([*CORE,*SECONDARY]),"center_dropout":0.0}
    cfg=TrainConfig.from_dict(changes)
    m=build_model(cfg,tiny=True);set_training(m,cfg);x=inputs()
    labels=torch.tensor([[4,4,1,1,1,1,1,4,4,4]])
    bank=F.normalize(torch.randn(5,32),dim=-1);bank[-1]=float('nan')
    torch.manual_seed(20)
    guides,centers,mask=build_centers(labels,bank,cfg);x.update(guides)
    # CPU autocast catches dtype mismatches without pretending to test CUDA AMP.
    with torch.autocast('cpu',dtype=torch.bfloat16):
        out=m(x)
        loss,parts,weighted,_=all_losses(m,out,labels,torch.tensor([1]),cfg,centers,mask,.5,torch.ones(5))
    loss.backward()
    assert all(torch.isfinite(v) for v in parts.values())
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert any(p.grad is not None for p in m.temporal_av_layer.parameters())
    assert any(p.grad is not None for p in m.manifold_adapter.parameters())
    assert all(p.grad is None for p in m.modality_trunks.parameters())
