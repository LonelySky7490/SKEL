"""Rebuild human and machine reports from committed artifacts, at any stage."""
import csv
import math
from pathlib import Path
from statistics import mean,stdev
from .config import canonical_hash
from .storage import read_json,atomic_json


def generate_report(output):
    output=Path(output);state=read_json(output/'suite_state.json')
    rows=[]
    for key,job in state['jobs'].items():
        result_path=Path(job['output'])/'result.json'
        result=read_json(result_path) if result_path.exists() else None
        record={'job_id':key,'status':job['status'],'stages':','.join(sorted({m['stage'] for m in job['memberships']})),
                'factors':' | '.join('+'.join(m['factors']) or 'baseline' for m in job['memberships']),
                'seed':job['config']['seed'],'epochs':job['config']['epochs'],'train_fraction':job['config']['train_fraction'],
                'val_fraction':job['config']['val_fraction'],'val_avg':result['val']['total']['avg'] if result else None,
                'best_epoch':result['best_epoch']+1 if result else None,'elapsed_hours':result['elapsed']/3600 if result else None,
                'peak_gpu_gb':result.get('peak_gpu_memory_bytes',0)/(1024**3) if result else None,
                'config_json':str(output/'jobs'/f'{key}.json')}
        rows.append(record)
    with (output/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['job_id','status'])
        writer.writeheader();writer.writerows(rows)
    # Exact core singleton/pair effects on the SAME screening fidelity and seed.
    screen={}
    for item in state['stages'].get('screen',[]):
        p=Path(state['jobs'][item['job_id']]['output'])/'result.json'
        if p.exists():screen[tuple(sorted(item['factors']))]=read_json(p)['val']['total']['avg']
    baseline=screen.get(())
    effects=[]
    if baseline is not None:
        for factors,score in screen.items():
            if len(factors)==1:
                effects.append({'factors':list(factors),'gain_pp':100*(score-baseline),'interaction_pp':None})
            elif len(factors)==2 and all((x,) in screen for x in factors):
                interaction=score-screen[(factors[0],)]-screen[(factors[1],)]+baseline
                effects.append({'factors':list(factors),'gain_pp':100*(score-baseline),'interaction_pp':100*interaction})
    atomic_json(output/'screen_effects.json',{'fidelity':'screen only; not a test score or statistical significance claim','effects':effects})
    methods={}
    for item in state['stages'].get('confirmation',[]):
        job=state['jobs'][item['job_id']]
        key=canonical_hash({k:v for k,v in job['config'].items() if k not in ('seed','epochs','train_fraction','val_fraction')})
        entry=methods.setdefault(key,{'factors':item['factors'],'baseline':item['family']=='baseline','seeds':{}})
        out=Path(job['output']);seed=str(job['config']['seed'])
        row={}
        for filename,name in [('result.json','val'),('test_metrics.json','test_raw'),('test_postprocessed.json','test_post')]:
            path=out/filename
            if path.exists():
                content=read_json(path)
                row[name]=content['val'] if name=='val' else content['metrics'] if name=='test_raw' else content['test']
        entry['seeds'][seed]=row
    summaries=[];baseline_method=next((m for m in methods.values() if m['baseline']),None)
    for key,method in methods.items():
        statistics={}
        for phase in ('val','test_raw','test_post'):
            statistics[phase]={}
            for split in ('total','seen','unseen'):
                statistics[phase][split]={}
                for metric in ('acc','seg','eve','avg'):
                    values=[x[phase][split][metric] for x in method['seeds'].values() if phase in x and x[phase][split][metric] is not None]
                    statistics[phase][split][metric]={'n':len(values),'mean':mean(values) if values else None,'std':stdev(values) if len(values)>1 else None}
        paired={}
        if baseline_method:
            for phase in ('val','test_raw','test_post'):
                values=[100*(row[phase]['total']['avg']-baseline_method['seeds'][seed][phase]['total']['avg'])
                        for seed,row in method['seeds'].items() if phase in row and seed in baseline_method['seeds'] and phase in baseline_method['seeds'][seed]]
                paired[phase]={'n':len(values),'mean_gain_pp':mean(values) if values else None,'std_gain_pp':stdev(values) if len(values)>1 else None}
        summaries.append({'method_id':key,**method,'statistics':statistics,'paired_gain':paired})
    atomic_json(output/'summary.json',{'status':state['status'],'unit':'metrics in [0,1], gains in percentage points','methods':summaries})
    lines=['# SKEL 自动实验报告','',f'队列状态：`{state["status"]}`。已用运行时间：{state["spent_seconds"]/3600:.2f} 小时。',
           '', '训练、筛选、确认与测试的记录分开保存。筛选分数不能当作完整训练或测试成绩。',
           '', '| 方法 | 种子数 | Val Avg | Test 原始 Avg | Test 后处理 Avg | 原始 Test 配对提升 |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    def fmt(stats):
        if stats['mean'] is None:return '待完成'
        return f'{100*stats["mean"]:.3f}' + (f' ± {100*stats["std"]:.3f}' if stats['std'] is not None else '')
    for method in summaries:
        name='B0 原始 SKEL' if method['baseline'] else '+'.join(method['factors'])
        s=method['statistics'];gain=method['paired_gain'].get('test_raw',{}).get('mean_gain_pp')
        lines.append(f'| {name} | {len(method["seeds"])} | {fmt(s["val"]["total"]["avg"])} | {fmt(s["test_raw"]["total"]["avg"])} | {fmt(s["test_post"]["total"]["avg"])} | {gain:+.3f} pp |' if gain is not None else
                     f'| {name} | {len(method["seeds"])} | {fmt(s["val"]["total"]["avg"])} | {fmt(s["test_raw"]["total"]["avg"])} | {fmt(s["test_post"]["total"]["avg"])} | 待完成 |')
    lines += ['', '## 记录文件','', '- `results.csv`：所有实际运行及其精确配置。',
              '- `coverage.csv`：每个假设与组合的阶段、状态；共享配置只计算一次。',
              '- `screen_effects.json`：同一筛选基线下的单项收益与两两交互量。',
              '- `summary.json`：Seen / Unseen / Total 三项指标、种子方差、配对差值。',
              '- `selection.json` 与 `postprocess_frozen.json`：读取 Test 成绩前冻结的模型和后处理选择。',
              '', '没有三个种子的结果不代表零方差；没有测试结果的实验不会填写推测数值。']
    if any(j['config'].get('synthetic') for j in state['jobs'].values()):
        lines.insert(2,'**这是合成数据流程自检，所有分数均不能作为 SKEL 实验结果。**')
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('output');generate_report(p.parse_args().output)
