"""Persistent staged experiment DAG. No AI, no test-set model selection."""
import argparse
import copy
import traceback
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .config import TrainConfig,canonical_hash,patched
from .catalog import CORE,SECONDARY,initial_candidates,interaction_candidates,tuning_candidates
from .storage import read_json,atomic_json,lock_file,code_fingerprint

ROOT=Path(__file__).resolve().parents[1]
PAUSED=75


def scientific_config(cfg):
    return {k:v for k,v in cfg.items() if k not in ('seed','epochs','train_fraction','val_fraction')}


def load_server(path,overrides):
    server=read_json(path)
    allowed={'data_root','weights','output_root','gpu_ids','workers','cpu_threads','deterministic','save_every',
             'log_every','wall_budget_hours','profile','seed','confirmation_seeds','screen_epochs',
             'screen_train_fraction','screen_val_fraction','full_epochs','full_candidates','confirm_candidates',
             'interaction_core','interaction_secondary','enable_tuning','base_overrides','synthetic'}
    if set(server)-allowed:raise ValueError(f'Unknown server configuration: {set(server)-allowed}')
    server.update({k:v for k,v in overrides.items() if v is not None})
    for k in ('data_root','weights','output_root'):
        p=Path(os.path.expandvars(os.path.expanduser(server[k])))
        server[k]=str((ROOT/p).resolve() if not p.is_absolute() else p.resolve())
    if server['screen_epochs']<2:raise ValueError('Screening needs at least 2 epochs: epoch 1 has no center bank')
    if server['full_candidates']<1 or server['confirm_candidates']<1:raise ValueError('At least one candidate required')
    if len(set(server['confirmation_seeds']))!=len(server['confirmation_seeds']):raise ValueError('Duplicate confirmation seeds')
    if server['seed'] not in server['confirmation_seeds']:raise ValueError('Initial seed must be in confirmation_seeds')
    if len(server['confirmation_seeds'])<3:raise ValueError('At least three confirmation seeds required')
    if server['full_epochs']<server['screen_epochs']:raise ValueError('Full epochs must cover the screening horizon')
    if server['confirm_candidates']>server['full_candidates']:raise ValueError('confirm_candidates exceeds full_candidates')
    if server['wall_budget_hours']<=0:raise ValueError('wall_budget_hours must be positive')
    if not server['gpu_ids'] or len(set(server['gpu_ids']))!=len(server['gpu_ids']):raise ValueError('GPU indices must be nonempty and unique')
    for name in ('cpu_threads','save_every','log_every'):
        if not isinstance(server[name],int) or server[name]<1:raise ValueError(f'{name} must be a positive integer')
    if server['workers']<0:raise ValueError('workers cannot be negative')
    return server


class AdoptedWorker:
    """Observe an orphan without launching a second worker or signaling a reused PID."""
    def __init__(self,pid,command):self.pid=pid;self.command=command
    def poll(self):
        return None if worker_matches(self.pid,self.command) else 0


def worker_matches(pid,command):
    if not pid:return False
    # Linux exposes exact argument boundaries; no subprocess or PID substring match.
    proc=Path('/proc')/str(pid)
    if Path('/proc/self/cmdline').exists():
        try:
            actual=(proc/'cmdline').read_bytes().decode().split('\0')
            return actual[1:len(command)]==command[1:]
        except OSError:return False
    try:
        result=subprocess.run(['ps','-p',str(pid),'-o','stat=','-o','args=','-ww'],capture_output=True,text=True,check=True)
    except (subprocess.CalledProcessError,OSError):return False
    fields=result.stdout.strip().split(None,1)
    return len(fields)==2 and not fields[0].startswith('Z') and all(arg in fields[1] for arg in command[1:])


class Suite:
    def __init__(self,server,retry_failed=False):
        self.server=server;self.output=Path(server['output_root']);self.output.mkdir(parents=True,exist_ok=True)
        self.runtime_path=self.output/'runtime.json'
        self.stop=False;self.retry_failed=retry_failed
        self.active={};self.started=time.monotonic();self.carried=0
        self.state_path=self.output/'suite_state.json'
        protocol={k:v for k,v in server.items() if k not in ('gpu_ids','workers','cpu_threads','save_every','log_every','wall_budget_hours','data_root','weights','output_root')}
        self.protocol_hash=canonical_hash(protocol)
        self.state=read_json(self.state_path) if self.state_path.exists() else {
            'version':1,'protocol_hash':self.protocol_hash,'stage':'screen','stages':{},'jobs':{},'tasks':{},
            'spent_seconds':0.0,'status':'planned','decisions':[], 'created':time.time()}
        if self.state['protocol_hash']!=self.protocol_hash:raise RuntimeError('Experimental protocol changed. Use a different output_root.')
        self.carried=self.state['spent_seconds']
        self.base=patched(TrainConfig().to_dict(),{**server.get('base_overrides',{}),'seed':server['seed'],
                     'epochs':server['screen_epochs'],'train_fraction':server['screen_train_fraction'],
                     'val_fraction':server['screen_val_fraction'],'synthetic':server.get('synthetic',False)})

    def save(self):
        self.state['spent_seconds']=self.carried+time.monotonic()-self.started
        self.state['updated']=time.time();atomic_json(self.state_path,self.state)

    def register(self,candidates,stage):
        entries=[]
        for candidate in candidates:
            cfg=candidate['config'];key='run_'+canonical_hash(cfg)[:16]
            if key not in self.state['jobs']:
                job={'id':key,'config':cfg,'output':str(self.output/'runs'/key),
                     'status':'pending','attempts':0,'memberships':[]}
                self.state['jobs'][key]=job
                atomic_json(self.output/'jobs'/f'{key}.json',{k:v for k,v in job.items() if k in ('id','config','output')})
            job=self.state['jobs'][key]
            membership={'stage':stage,'family':candidate['family'],'factors':candidate['factors'],'candidate_id':candidate['id']}
            if membership not in job['memberships']:job['memberships'].append(membership)
            entries.append({**candidate,'job_id':key})
        # Deduplicate actual computations while retaining every hypothesis membership.
        self.state['stages'][stage]=entries
        self.save();self.export_coverage()

    def export_coverage(self):
        rows=[]
        for stage,entries in self.state['stages'].items():
            for entry in entries:
                job=self.state['jobs'][entry['job_id']]
                rows.append({'stage':stage,'job_id':job['id'],'family':entry['family'],
                             'factors':'+'.join(entry['factors']) or 'baseline','status':job['status'],
                             'config_hash':canonical_hash(job['config'])})
        path=self.output/'coverage.csv'
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['stage','job_id','family','factors','status','config_hash'])
            writer.writeheader();writer.writerows(rows)
        atomic_json(self.output/'hypotheses.json',{'core':CORE,'secondary':SECONDARY,
                    'profile':self.server['profile'],'coverage':'all core singletons, exact pairs, all-on and leave-one-out; secondary singletons; adaptive interactions' if self.server['profile']=='balanced' else self.server['profile'],
                    'uncovered_by_balanced':'Most core combinations of size 3-6 and most secondary interactions; use full profile for exhaustive core and all compatible factor pairs.'})

    def preflight(self):
        # Keep torch/OpenMP/CUDA out of the controller. This also avoids inherited
        # runtime state in subprocesses and reserves GPU memory for workers.
        config_path=self.output/'preflight_input.json';evidence_path=self.output/'preflight_result.json'
        atomic_json(config_path,self.server)
        subprocess.run([sys.executable,'-m','skel_exp.preflight','--server',str(config_path),
                        '--output',str(evidence_path)],cwd=ROOT,check=True)
        evidence=read_json(evidence_path)
        runtime={**self.server,**evidence}
        if self.runtime_path.exists():
            old=read_json(self.runtime_path)
            for key in ('code_hash','asset_hashes'):
                if old[key]!=runtime[key]:raise RuntimeError(f'{key} changed since previous launch; refusing to mix runs')
            for key in ('torch','torchvision','torchaudio','numpy','sklearn','scipy','python','dependencies'):
                if old['environment'].get(key)!=runtime['environment'].get(key):raise RuntimeError(f'Runtime dependency {key} changed')
        atomic_json(self.runtime_path,runtime)
        atomic_json(self.output/'environment.json',runtime['environment'])
        self.state['status']='running';self.save()

    def handler(self,signum,frame):self.stop=True

    def budget_left(self):
        return self.server['wall_budget_hours']*3600-(self.carried+time.monotonic()-self.started)

    def command(self,task):
        job_path=str(self.output/'jobs'/f'{task["job_id"]}.json')
        if task['kind']=='train':return [sys.executable,'-m','skel_exp.trainer','--job',job_path,'--runtime',str(self.runtime_path)]
        if task['kind'] in ('postprocess','test_postprocessed'):
            return [sys.executable,'-m','skel_exp.postprocess','--job',job_path,'--mode',
                    'select' if task['kind']=='postprocess' else 'test']
        return [sys.executable,'-m','skel_exp.evaluate','--job',job_path,'--runtime',str(self.runtime_path),'--split',task['kind']]

    def artifact_exists(self,task):
        job=self.state['jobs'][task['job_id']];out=Path(job['output']);kind=task['kind']
        try:
            best=read_json(out/'best.json')
            if best['config']!=job['config'] or not (out/'best.pt').is_file():return False
            if kind=='train':
                result=read_json(out/'result.json')
                return result['config']==job['config'] and result['identity']==best['identity']
            if kind=='postprocess':
                result=read_json(out/'postprocess_selection.json')
                return result['checkpoint']==best and len(result['grid'])==60
            if kind=='test_postprocessed':
                result=read_json(out/'test_postprocessed.json')
                return result['checkpoint']==best and result['parameters']==read_json(out/'postprocess_selection.json')['chosen']['parameters']
            result=read_json(out/f'{kind}_metrics.json')
            return (result['checkpoint_identity']==best['identity'] and result['epoch']==best['epoch']
                    and result['variant']==best['variant'] and (out/f'{kind}_cache.npz').stat().st_size>0)
        except (OSError,ValueError,KeyError,TypeError):return False

    def adopt_worker(self,task):
        job=self.state['jobs'][task['job_id']]
        pid=task.get('pid')
        lockname='worker.lock' if task['kind']=='train' else task['kind']+'.worker.lock'
        if not worker_matches(pid,self.command(task)):
            try:pid=read_json(Path(job['output'])/lockname)['pid']
            except (OSError,ValueError,KeyError):return None
        return AdoptedWorker(pid,self.command(task)) if worker_matches(pid,self.command(task)) else None

    def execute(self,job_ids,kind='train'):
        ids=[]
        available=list(self.server['gpu_ids'])
        for job_id in dict.fromkeys(job_ids):
            task_id=kind+':'+job_id;ids.append(task_id)
            task=self.state['tasks'].setdefault(task_id,{'job_id':job_id,'kind':kind,'status':'pending','attempts':0})
            orphan=self.adopt_worker(task)
            if orphan:
                gpu=task.get('gpu',available[0] if available else self.server['gpu_ids'][0])
                if gpu in available:available.remove(gpu)
                self.active[task_id]=(orphan,gpu,None)
                task.update(status='running',pid=orphan.pid)
                print(f'ADOPT {task_id} pid={orphan.pid}',flush=True)
            elif self.artifact_exists(task):task['status']='complete'
            elif task['status'] in ('running','paused','complete'):task['status']='pending'
            elif task['status']=='failed' and self.retry_failed:task['status']='pending'
            if kind=='train':self.state['jobs'][job_id]['status']=task['status']
        pending=[x for x in ids if self.state['tasks'][x]['status']=='pending']
        termination_time=None
        visible=os.environ.get('CUDA_VISIBLE_DEVICES')
        while pending or self.active:
            if self.budget_left()<=0:self.stop=True
            while pending and available and not self.stop:
                task_id=pending.pop(0);task=self.state['tasks'][task_id];gpu=available.pop(0)
                env=os.environ.copy()
                env['CUDA_VISIBLE_DEVICES']=visible.split(',')[gpu] if visible else str(gpu)
                env['OMP_NUM_THREADS']=str(self.server['cpu_threads']);env['MKL_NUM_THREADS']=str(self.server['cpu_threads'])
                env['LOKY_MAX_CPU_COUNT']=str(self.server['cpu_threads'])
                job=self.state['jobs'][task['job_id']];Path(job['output']).mkdir(parents=True,exist_ok=True)
                log=open(Path(job['output'])/(kind+'.log'),'a',buffering=1)
                process=subprocess.Popen(self.command(task),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                self.active[task_id]=(process,gpu,log)
                task.update(status='running',attempts=task['attempts']+1,pid=process.pid,gpu=gpu,started=time.time())
                if kind=='train':job.update(status='running',attempts=task['attempts'])
                print(f'START {task_id} gpu={gpu}',flush=True);self.save()
            if self.stop and self.active and termination_time is None:
                termination_time=time.monotonic()
                for process,_,_ in self.active.values():
                    if process.poll() is None:
                        try:os.killpg(process.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
            for task_id,(process,gpu,log) in list(self.active.items()):
                code=process.poll()
                if code is None:
                    if termination_time and time.monotonic()-termination_time>120:
                        try:os.killpg(process.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                    continue
                if log is not None:log.close()
                if gpu in self.server['gpu_ids'] and gpu not in available:available.append(gpu)
                del self.active[task_id]
                task=self.state['tasks'][task_id]
                status='complete' if code==0 and self.artifact_exists(task) else ('paused' if self.stop or code==PAUSED else 'failed')
                task.update(status=status,exit_code=code,finished=time.time());task.pop('pid',None)
                if kind=='train':self.state['jobs'][task['job_id']]['status']=status
                print(f'{status.upper()} {task_id} exit={code}',flush=True)
                self.save();self.export_coverage()
            if self.stop and not self.active:
                self.state['status']='budget_paused' if self.budget_left()<=0 else 'interrupted'
                self.save();return False
            if pending or self.active:
                self.save();time.sleep(1)
        if self.stop or self.budget_left()<=0:
            self.state['status']='budget_paused' if self.budget_left()<=0 else 'interrupted'
            self.save();return False
        return True

    def ranked(self,stages):
        results=[];seen=set()
        for stage in stages:
            for entry in self.state['stages'].get(stage,[]):
                job_id=entry['job_id']
                if job_id in seen:continue
                seen.add(job_id)
                path=Path(self.state['jobs'][job_id]['output'])/'result.json'
                if not path.exists():continue
                result=read_json(path)
                results.append({**entry,'score':result['val']['total']['avg']})
        return sorted(results,key=lambda r:(-r['score'],r['job_id']))

    def advance(self):
        profile=self.server['profile']
        if 'screen' not in self.state['stages']:self.register(initial_candidates(self.base,profile),'screen')
        stages=['screen','interactions','tuning','full','confirmation']
        for stage in stages:
            self.state['stage']=stage;self.save()
            if stage not in self.state['stages']:
                ranked=self.ranked(['screen','interactions','tuning'])
                if not ranked:raise RuntimeError('No successful screening jobs; inspect failure.json and train.log')
                if stage=='interactions':
                    rows=interaction_candidates(self.base,self.ranked(['screen']),self.server['interaction_secondary'],self.server['interaction_core']) if profile!='smoke' else []
                elif stage=='tuning':
                    rows=tuning_candidates(ranked[0]) if self.server['enable_tuning'] and profile!='smoke' else []
                elif stage=='full':
                    baseline=next(r for r in self.state['stages']['screen'] if r['family']=='baseline')
                    chosen=[baseline]+[r for r in ranked if r['family']!='baseline'][:self.server['full_candidates']]
                    rows=[];configs=set()
                    for item in chosen:
                        cfg=patched(item['config'],{'epochs':self.server['full_epochs'],'train_fraction':1.0,'val_fraction':1.0})
                        key=canonical_hash(cfg)
                        if key in configs:continue
                        configs.add(key);rows.append({**item,'id':'full_'+key[:12],'config':cfg})
                    self.state['decisions'].append({'stage':'full','rule':'baseline plus top screening validation Avg; restart from pretrained initialization',
                                                    'chosen':[r['id'] for r in rows]})
                elif stage=='confirmation':
                    full=self.ranked(['full'])
                    baseline=next((r for r in full if r['family']=='baseline'),None)
                    if baseline is None:raise RuntimeError('Full-data baseline failed; comparison cannot be finalized')
                    chosen=[baseline]+[r for r in full if r['family']!='baseline'][:self.server['confirm_candidates']]
                    rows=[]
                    for item in chosen:
                        for seed in self.server['confirmation_seeds']:
                            cfg=patched(item['config'],{'seed':seed})
                            rows.append({**item,'id':'confirm_'+canonical_hash(cfg)[:12],'config':cfg})
                    self.state['decisions'].append({'stage':'confirmation','rule':'baseline and best full-data validation candidates; same three seeds',
                                                    'chosen':[r['id'] for r in rows]})
                self.register(rows,stage)
            entries=self.state['stages'][stage]
            if not self.execute([r['job_id'] for r in entries]):return PAUSED
            self.write_timing()
        return self.finalize()

    def write_timing(self):
        finished=[]
        for job in self.state['jobs'].values():
            p=Path(job['output'])/'result.json'
            if p.exists():finished.append(read_json(p))
        if not finished:return
        screen=[r['elapsed'] for r in finished if r['config']['train_fraction']<1]
        full=[r['elapsed'] for r in finished if r['config']['train_fraction']==1]
        average_screen=sum(screen)/len(screen) if screen else None
        average_full=sum(full)/len(full) if full else None
        projected_full=average_full or (average_screen*self.server['full_epochs']/self.server['screen_epochs']/self.server['screen_train_fraction'] if average_screen else None)
        expected_full=1+self.server['full_candidates']+(1+self.server['confirm_candidates'])*(len(self.server['confirmation_seeds'])-1)
        remaining_full=max(0,expected_full-len(full))
        projected_hours=projected_full*remaining_full/3600/len(self.server['gpu_ids']) if projected_full else None
        atomic_json(self.output/'timing.json',{'finished_runs':len(finished),'screen_mean_seconds':sum(screen)/len(screen) if screen else None,
                   'full_mean_seconds':sum(full)/len(full) if full else None,'remaining_wall_budget_seconds':max(0,self.budget_left()),
                   'remaining_full_runs_upper_bound':remaining_full,'projected_full_and_confirmation_wall_hours':projected_hours,
                   'projection_basis':'full-run measurements' if average_full else 'screen measurements scaled by epochs and training fraction; rough only',
                   'projection_excludes':'unfinished screening, interactions, tuning, final inference, postprocessing and launch overhead',
                   'budget_warning':bool(projected_hours is not None and projected_hours*3600>self.budget_left()),
                   'note':'Measured costs only. The 96 hour cap is enforced; it is not a promise all runs fit.'})

    def finalize(self):
        from .report import generate_report
        entries=self.state['stages']['confirmation'];job_ids=list(dict.fromkeys(e['job_id'] for e in entries))
        if any(self.state['jobs'][j]['status']!='complete' for j in job_ids):
            self.state['status']='failed';self.save();generate_report(self.output)
            raise RuntimeError('Some confirmation runs failed. Fix the cause and resume with --retry-failed.')
        # Freeze model identities and selected epochs BEFORE reading any Test scores.
        selection_path=self.output/'selection.json'
        if not selection_path.exists():
            atomic_json(selection_path,{'selection_split':'val','frozen_at':time.time(),'jobs':job_ids,
                'checkpoints':{j:read_json(Path(self.state['jobs'][j]['output'])/'best.json') for j in job_ids},
                'rule':'Confirmed baseline and candidates. No test result used for selection.'})
        elif read_json(selection_path)['jobs']!=job_ids:raise RuntimeError('Frozen final selection differs from current plan')
        self.state['stage']='validation_cache';self.save()
        if not self.execute(job_ids,'val'):return PAUSED
        if any(not self.artifact_exists({'job_id':j,'kind':'val'}) for j in job_ids):raise RuntimeError('Validation caching failed')
        self.state['stage']='postprocess_selection';self.save()
        if not self.execute(job_ids,'postprocess'):return PAUSED
        if any(not self.artifact_exists({'job_id':j,'kind':'postprocess'}) for j in job_ids):
            raise RuntimeError('Validation postprocessing failed')
        # One postprocessing setting per method, chosen by mean Val Avg across seeds.
        method_groups={}
        for j in job_ids:
            key=canonical_hash(scientific_config(self.state['jobs'][j]['config']))
            method_groups.setdefault(key,[]).append(j)
        post_path=self.output/'postprocess_frozen.json'
        if not post_path.exists():
            frozen={}
            for key,members in method_groups.items():
                grids=[read_json(Path(self.state['jobs'][j]['output'])/'postprocess_selection.json')['grid'] for j in members]
                means={}
                for grid in grids:
                    for item in grid:
                        pkey=canonical_hash(item['parameters']);record=means.setdefault(pkey,{'parameters':item['parameters'],'scores':[]})
                        record['scores'].append(item['val']['total']['avg'])
                ranked=sorted(means.values(),key=lambda r:(-sum(r['scores'])/len(r['scores']),sum(abs(v) for v in r['parameters'].values()),canonical_hash(r['parameters'])))
                frozen[key]={'members':members,'parameters':ranked[0]['parameters'],'validation_scores':ranked[0]['scores']}
            atomic_json(post_path,{'selection_split':'val','methods':frozen,'frozen_at':time.time()})
        for record in read_json(post_path)['methods'].values():
            for j in record['members']:
                p=Path(self.state['jobs'][j]['output'])/'postprocess_selection.json';selection=read_json(p)
                selection['chosen']=next(x for x in selection['grid'] if x['parameters']==record['parameters'])
                selection['selected_by']='mean validation Avg across confirmation seeds';atomic_json(p,selection)
        self.state['stage']='final_test';self.save()
        if not self.execute(job_ids,'test'):return PAUSED
        if any(not self.artifact_exists({'job_id':j,'kind':'test'}) for j in job_ids):raise RuntimeError('Final test caching failed')
        if not self.execute(job_ids,'test_postprocessed'):return PAUSED
        if any(not self.artifact_exists({'job_id':j,'kind':'test_postprocessed'}) for j in job_ids):
            raise RuntimeError('Final postprocessing failed')
        self.state['stage']='done'
        self.state['status']='complete_with_failures' if any(t['status']=='failed' for t in self.state['tasks'].values()) else 'complete'
        self.save();self.export_coverage();generate_report(self.output)
        return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(ROOT/'configs/server.json'))
    p.add_argument('--data-root');p.add_argument('--weights');p.add_argument('--output-root')
    p.add_argument('--gpus',help='Visible CUDA indices, e.g. 0 or 0,1')
    p.add_argument('--budget-hours',type=float);p.add_argument('--profile',choices=['balanced','full','smoke'])
    p.add_argument('--plan-only',action='store_true');p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--smoke',action='store_true');p.add_argument('--status',action='store_true')
    args=p.parse_args()
    overrides={'data_root':args.data_root,'weights':args.weights,'output_root':args.output_root,
               'gpu_ids':[int(x) for x in args.gpus.split(',')] if args.gpus else None,
               'wall_budget_hours':args.budget_hours,'profile':args.profile}
    if args.smoke:
        overrides.update(profile='smoke',synthetic=True,screen_epochs=2,full_epochs=2,
                         screen_train_fraction=1.0,screen_val_fraction=1.0,
                         full_candidates=1,confirm_candidates=1,confirmation_seeds=[54321,12345,2026],
                         base_overrides={'batch_size':4,'eval_batch_size':4,'synthetic_samples':12,'amp':'none','aux_weight':1.0},
                         workers=0,cpu_threads=1)
        if not args.output_root:overrides['output_root']=str(ROOT/'experiments/smoke')
    server=load_server(args.config,overrides)
    if args.status:
        state_path=Path(server['output_root'])/'suite_state.json'
        print(json.dumps(read_json(state_path) if state_path.exists() else {'status':'not_started'},ensure_ascii=False,indent=2))
        return 0
    with lock_file(Path(server['output_root'])/'suite.lock'):
        suite=Suite(server,args.retry_failed)
        if args.status:
            print(json.dumps(suite.state,ensure_ascii=False,indent=2));return 0
        if args.plan_only:
            if 'screen' not in suite.state['stages']:suite.register(initial_candidates(suite.base,server['profile']),'screen')
            print(f'Planned {len(suite.state["jobs"])} initial jobs. Adaptive stages are generated deterministically after screening.')
            return 0
        old_status=suite.state['status']
        suite.preflight()
        if old_status in ('complete','complete_with_failures') and not args.retry_failed:
            suite.state['status']=old_status;suite.save();return 0
        for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,suite.handler)
        try:return suite.advance()
        except Exception:
            suite.state['status']='failed'
            atomic_json(suite.output/'suite_failure.json',{'error':traceback.format_exc(),'time':time.time()})
            raise
        finally:
            suite.save();suite.export_coverage()
            from .report import generate_report
            generate_report(suite.output)


if __name__=='__main__':raise SystemExit(main())
