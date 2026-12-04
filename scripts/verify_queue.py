#!/usr/bin/env python3
"""CPU integration audit: budget pause, two logical slots, controller death/adoption and idempotence.

All children and signals belong to this script's newly created synthetic suite.
This verifies process orchestration, not CUDA or research performance.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text())


def wait_for(check,seconds=90):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        result=check()
        if result:return result
        time.sleep(.05)
    raise TimeoutError('Expected queue transition was not observed')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-root',required=True)
    args=p.parse_args();out=Path(args.output_root).resolve()
    if out.exists():raise ValueError('Use a fresh output-root for this audit')
    out.mkdir(parents=True)
    log_path=out/'integration.log';state_path=out/'suite_state.json'
    command=[sys.executable,'-m','skel_exp.suite','--smoke','--gpus','0,1','--output-root',str(out)]
    pids=[];controller=None
    with log_path.open('a',buffering=1) as log:
        def launch(budget):
            return subprocess.Popen(command+['--budget-hours',str(budget)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            controller=launch(.00001)
            assert controller.wait(timeout=90)==75
            state=read(state_path)
            assert state['status']=='budget_paused'
            assert all(t['attempts']==0 for t in state['tasks'].values())
            print('PASS: budget cap paused before starting training',flush=True)
            controller=launch(1)
            def running():
                state=read(state_path)
                tasks=[t for t in state['tasks'].values() if t['status']=='running']
                return tasks if len(tasks)==2 else None
            tasks=wait_for(running)
            pids=[t['pid'] for t in tasks]
            for pid in pids:os.kill(pid,signal.SIGSTOP)
            controller.kill();controller.wait(timeout=10)
            controller=launch(1)
            wait_for(lambda:log_path.read_text().count('ADOPT train:')>=2)
            assert all(t['attempts']==1 for t in read(state_path)['tasks'].values())
            for pid in pids:os.kill(pid,signal.SIGCONT)
            pids=[]
            print('PASS: both orphan workers adopted without duplicate attempts',flush=True)
            assert controller.wait(timeout=900)==0,log_path.read_text()[-6000:]
            state=read(state_path)
            assert state['status']=='complete'
            assert len(state['jobs'])==6 and len(state['tasks'])==30
            assert all(t['status']=='complete' and t['attempts']==1 for t in state['tasks'].values())
            assert (out/'REPORT.md').exists()
            selected=read(out/'selection.json');post=read(out/'postprocess_frozen.json')
            test_tasks=[t for t in state['tasks'].values() if t['kind']=='test']
            assert all(t['started']>=selected['frozen_at'] and t['started']>=post['frozen_at'] for t in test_tasks)
            print('PASS: full pipeline completed, selections frozen before Test',flush=True)
            attempts={k:t['attempts'] for k,t in state['tasks'].items()}
            controller=launch(1);assert controller.wait(timeout=90)==0
            assert {k:t['attempts'] for k,t in read(state_path)['tasks'].items()}==attempts
            print('PASS: rerunning completed suite launches no additional workers',flush=True)
            report={'synthetic':True,'status':'passed','training_runs':6,'completed_tasks':30,
                    'logical_slots':2,'budget_pause':True,'orphan_adoption':True,
                    'frozen_before_test':True,'idempotent_rerun':True,'time':time.time()}
            (out/'integration_audit.json').write_text(json.dumps(report,indent=2)+'\n')
        finally:
            for pid in pids:
                try:os.kill(pid,signal.SIGCONT)
                except ProcessLookupError:pass
            if controller is not None and controller.poll() is None:
                controller.terminate()
                try:controller.wait(timeout=30)
                except subprocess.TimeoutExpired:controller.kill();controller.wait()
            # Clean up only worker IDs read from this newly-created suite.
            if state_path.exists():
                from skel_exp.suite import worker_matches
                for task in read(state_path)['tasks'].values():
                    if task.get('pid'):
                        job_path=str(out/'jobs'/f'{task["job_id"]}.json')
                        module='skel_exp.trainer' if task['kind']=='train' else 'skel_exp.evaluate'
                        if worker_matches(task['pid'],[sys.executable,'-m',module,'--job',job_path]):
                            try:os.kill(task['pid'],signal.SIGTERM)
                            except ProcessLookupError:pass
    return 0


if __name__=='__main__':
    sys.path.insert(0,str(ROOT))
    raise SystemExit(main())
