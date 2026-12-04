"""Contracts with observable consequences: time alignment, augmentation and queue recovery."""
import json
import random
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
import torch
from PIL import Image
from skel_exp.data import audio_segments,visual_frames,EpochSampler,stratified_rows
from skel_exp.config import TrainConfig
from skel_exp.storage import atomic_json,read_json
from skel_exp.suite import Suite,load_server,worker_matches
from skel_exp.catalog import initial_candidates
from skel_exp.postprocess import select_on_validation


def test_audio_context_aligns_to_label_and_repeated_audio_matches_reference():
    wave=torch.arange(160000,dtype=torch.float32).reshape(1,-1)
    with patch('skel_exp.data.torchaudio.load',return_value=(wave,16000)),patch('skel_exp.data.mel',side_effect=lambda x:x):
        repeated=audio_segments('unused','repeat1',random.Random(1))
        context=audio_segments('unused','context2',random.Random(1))
    torch.testing.assert_close(repeated[3,0,:16000],wave[0,48000:64000])
    torch.testing.assert_close(repeated[3,0,:16000],repeated[3,0,16000:])
    torch.testing.assert_close(context[3,0],wave[0,40000:72000])
    assert context[0,0,:8000].count_nonzero()==0
    assert context[-1,0,-8000:].count_nonzero()==0


def test_visual_augmentation_is_shared_and_replayable(tmp_path):
    pixels=np.random.default_rng(1).integers(0,256,(250,300,3),dtype=np.uint8)
    p=tmp_path/'frame.png';Image.fromarray(pixels).save(p)
    a=visual_frames([p,p],random.Random(10),True)
    b=visual_frames([p,p],random.Random(10),True)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    torch.testing.assert_close(a[0],a[1],rtol=0,atol=0)
    c=visual_frames([p,p],random.Random(11),True)
    assert not torch.equal(a,c)


def test_strata_and_sampler_do_not_depend_on_global_rng():
    rows=[{'cls_name':str(i%2),'cls_type':'close' if i<10 else 'open','vid_name':str(i)} for i in range(20)]
    ann={str(i):{'label':json.dumps([1]*(i%3)+[0]*(10-i%3))} for i in range(20)}
    first=stratified_rows(rows,ann,.2,1701)
    random.seed(99);torch.manual_seed(99)
    assert first==stratified_rows(rows,ann,.2,1701)
    strata=lambda rs:{(r['cls_name'],r['cls_type'],bool(sum(json.loads(ann[r['vid_name']]['label'])))) for r in rs}
    assert strata(first)==strata(rows)
    whole=list(EpochSampler(17,12,2))
    assert list(EpochSampler(17,12,2,7))==whole[7:]


def suite_for(tmp_path):
    root=Path(__file__).resolve().parents[1]
    server=load_server(root/'configs/server.json',{'output_root':str(tmp_path),'synthetic':True})
    suite=Suite(server)
    suite.register(initial_candidates(suite.base,'smoke'),'screen')
    return suite


def test_controller_rejects_changed_protocol_but_accepts_added_budget(tmp_path):
    suite=suite_for(tmp_path)
    Suite({**suite.server,'wall_budget_hours':120,'gpu_ids':[0,1]})
    with pytest.raises(RuntimeError,match='protocol changed'):
        Suite({**suite.server,'full_epochs':11})


def test_stale_or_live_worker_pid_is_verified_and_adopted(tmp_path,monkeypatch):
    suite=suite_for(tmp_path);job_id=next(iter(suite.state['jobs']))
    task={'job_id':job_id,'kind':'train'}
    # The child only sleeps; command identity, process groups and PID checks are real.
    command=[sys.executable,'-c','import time;time.sleep(30)',str(tmp_path/'unique_job_marker')]
    monkeypatch.setattr(suite,'command',lambda _:command)
    process=subprocess.Popen(command,start_new_session=True)
    try:
        assert worker_matches(process.pid,command)
        assert not worker_matches(process.pid,command+['different_job'])
        task['pid']=process.pid
        adopted=suite.adopt_worker(task)
        assert adopted.pid==process.pid and adopted.poll() is None
    finally:
        process.terminate();process.wait(timeout=5)
    assert suite.adopt_worker(task) is None


def test_budget_stops_before_starting_new_training(tmp_path):
    suite=suite_for(tmp_path);suite.server['wall_budget_hours']=0
    assert suite.execute(list(suite.state['jobs'])) is False
    assert suite.state['status']=='budget_paused'
    assert all(t['attempts']==0 for t in suite.state['tasks'].values())


def test_corrupt_or_wrong_config_artifact_is_not_accepted(tmp_path):
    suite=suite_for(tmp_path);job=next(iter(suite.state['jobs'].values()));out=Path(job['output'])
    out.mkdir(parents=True);(out/'result.json').write_text('{')
    assert not suite.artifact_exists({'job_id':job['id'],'kind':'train'})
    atomic_json(out/'best.json',{'config':{'wrong':True},'identity':'x'})
    (out/'best.pt').write_bytes(b'present')
    assert not suite.artifact_exists({'job_id':job['id'],'kind':'train'})


def test_postprocessing_resumes_without_recomputing_completed_grid(tmp_path,monkeypatch):
    cfg=TrainConfig(synthetic=True)
    atomic_json(tmp_path/'job.json',{'config':cfg.to_dict(),'output':str(tmp_path)})
    atomic_json(tmp_path/'best.json',{'identity':'test'})
    np.savez(tmp_path/'val_cache.npz',a=np.zeros((1,10,5),dtype='float32'))
    calls=[]
    def metrics(cache,cfg,params):
        calls.append(params)
        return {'total':{'avg':0.5}},None,None
    monkeypatch.setattr('skel_exp.postprocess.cache_metrics',metrics)
    assert select_on_validation(tmp_path/'job.json',lambda:len(calls)>=7) is None
    assert len(read_json(tmp_path/'postprocess_progress.json')['rows'])==7
    result=select_on_validation(tmp_path/'job.json')
    assert len(calls)==60 and len(result['grid'])==60
    assert result['chosen']['parameters']=={'background_bias':0,'smoothing':0,'text_blend':0}


def test_real_wav_and_png_decoding(tmp_path):
    import wave
    samples=(np.sin(np.arange(160000)*2*np.pi*440/16000)*16000).astype('<i2')
    wav=tmp_path/'audio.wav'
    with wave.open(str(wav),'wb') as stream:
        stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(16000);stream.writeframes(samples.tobytes())
    a=audio_segments(wav,'repeat1',random.Random(1))
    b=audio_segments(wav,'context2',random.Random(1))
    assert tuple(a.shape)==tuple(b.shape)==(10,1,128,204)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert not torch.equal(a[0],b[0])
