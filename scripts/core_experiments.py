"""Nine fixed full-data ablations, sharing the existing resumable worker engine.

Kept outside skel_exp so adding this entry point does not change the existing
full-suite code fingerprint. This file's own hash guards the core protocol.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from skel_exp.catalog import CORE, candidate
from skel_exp.config import TrainConfig, canonical_hash, patched
from skel_exp.storage import atomic_json, file_sha256, lock_file, read_json
from skel_exp.suite import PAUSED, Suite


def load_core_server(path, overrides=None, smoke=False):
    server = read_json(path)
    allowed = {'data_root', 'weights', 'output_root', 'gpu_ids', 'workers',
               'cpu_threads', 'deterministic', 'save_every', 'log_every',
               'wall_budget_hours', 'seed', 'epochs', 'base_overrides'}
    if set(server) - allowed:
        raise ValueError(f'Unknown core settings: {sorted(set(server) - allowed)}')
    if allowed - set(server):
        raise ValueError(f'Missing core settings: {sorted(allowed - set(server))}')
    overrides = overrides or {}
    if set(overrides) - allowed:
        raise ValueError('Unknown command override')
    server.update({k: v for k, v in overrides.items() if v is not None})
    for name in ('epochs', 'cpu_threads', 'save_every', 'log_every'):
        if type(server[name]) is not int or server[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    if server['epochs'] < 2:
        raise ValueError('At least two epochs are needed to exercise center-bank experiments')
    if type(server['workers']) is not int or server['workers'] < 0:
        raise ValueError('workers must be a nonnegative integer')
    if type(server['seed']) is not int or not 0 <= server['seed'] < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    if type(server['deterministic']) is not bool:
        raise ValueError('deterministic must be a JSON boolean')
    budget = server['wall_budget_hours']
    if not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget <= 0:
        raise ValueError('wall_budget_hours must be finite and positive')
    gpus = server['gpu_ids']
    if not gpus or any(type(g) is not int or g < 0 for g in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError('gpu_ids must contain unique nonnegative visible GPU indices')
    controlled = {key for changes in CORE.values() for key in changes}
    controlled.update(('seed', 'epochs', 'train_fraction', 'val_fraction', 'synthetic',
                       'cluster_enabled', 'pse_enabled'))
    if controlled.intersection(server['base_overrides']):
        raise ValueError('base_overrides cannot override core factors, full-data scope or required model branches')
    if smoke:
        server.update(epochs=2, workers=0, cpu_threads=1)
        server['base_overrides'] = {'batch_size': 4, 'eval_batch_size': 4,
                                    'amp': 'none', 'synthetic_samples': 12, 'aux_weight': 1.0}
        if overrides.get('output_root') is None:
            server['output_root'] = './experiments/core_smoke'
    for name in ('data_root', 'weights', 'output_root'):
        path = Path(os.path.expandvars(os.path.expanduser(server[name])))
        server[name] = str((ROOT / path).resolve() if not path.is_absolute() else path.resolve())
    # Adapt only the constructor contract; the original suite's adaptive stages
    # and three-seed confirmation are never invoked by CoreSuite.advance().
    server.update(profile='core_singletons_v1', synthetic=smoke,
                  screen_epochs=server['epochs'], screen_train_fraction=1.0,
                  screen_val_fraction=1.0, core_entry_sha256=file_sha256(__file__))
    patched(TrainConfig().to_dict(), server['base_overrides'])
    return server


def core_candidates(base):
    return [candidate(base, [], 'baseline')] + [candidate(base, [name], 'core') for name in CORE]


def generate_core_report(suite):
    rows = []
    baseline_val = baseline_test = None
    for entry in suite.state['stages'].get('core', []):
        job = suite.state['jobs'][entry['job_id']]
        out = Path(job['output'])
        result = read_json(out / 'result.json') if suite.artifact_exists({'job_id': job['id'], 'kind': 'train'}) else None
        tested = read_json(out / 'test_metrics.json') if suite.artifact_exists({'job_id': job['id'], 'kind': 'test'}) else None
        row = {'experiment': entry['factors'][0] if entry['factors'] else 'B0',
               'job_id': job['id'], 'training_status': job['status'],
               'test_status': suite.state['tasks'].get('test:' + job['id'], {}).get('status', 'pending'),
               'seed': job['config']['seed'], 'epochs': job['config']['epochs'],
               'best_epoch': result['best_epoch'] + 1 if result else None,
               'elapsed_hours': result['elapsed'] / 3600 if result else None}
        for phase, metrics in (('val', result['val'] if result else None),
                               ('test', tested['metrics'] if tested else None)):
            for group in ('total', 'seen', 'unseen'):
                for metric in ('acc', 'seg', 'eve', 'avg'):
                    row[f'{phase}_{group}_{metric}'] = metrics[group][metric] if metrics else None
        if row['experiment'] == 'B0':
            baseline_val, baseline_test = row['val_total_avg'], row['test_total_avg']
        for phase, base in (('val', baseline_val), ('test', baseline_test)):
            score = row[phase + '_total_avg']
            row[phase + '_gain_pp'] = 100 * (score - base) if score is not None and base is not None else None
        rows.append(row)
    atomic_json(suite.output / 'core_summary.json', {
        'status': suite.state['status'], 'synthetic': suite.server['synthetic'],
        'protocol': 'Nine predeclared single-seed ablations; full Train/Val; checkpoint by Val; raw Test only',
        'unit': 'metrics in [0,1]; gains in percentage points', 'experiments': rows})
    if rows:
        with (suite.output / 'core_results.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    def score(value):
        return '待完成' if value is None else f'{value * 100:.3f}'
    lines = ['# SKEL 核心单项实验', '', f'状态：`{suite.state["status"]}`。固定 9 个配置，单种子。',
             '', '所有数值来自实际完成的运行；单种子结果不能代表跨种子稳定性。',
             '', '| 实验 | 最佳轮次 | Val Avg | Test Avg | Test Seen Avg | Test Unseen Avg | Test 相对 B0 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    if suite.server['synthetic']:
        lines.insert(2, '**合成数据流程测试，以下分数不是模型实验成绩。**')
    for row in rows:
        gain = '待完成' if row['test_gain_pp'] is None else f'{row["test_gain_pp"]:+.3f} pp'
        lines.append(f'| {row["experiment"]} | {row["best_epoch"] or "待完成"} | '
                     f'{score(row["val_total_avg"])} | {score(row["test_total_avg"])} | '
                     f'{score(row["test_seen_avg"])} | {score(row["test_unseen_avg"])} | {gain} |')
    lines += ['', '完整 Acc / Segment F1 / Event F1 / Avg 见 `core_results.csv`。',
              '排列固定为 B0、C1～C8；Test 不参与模型选择，没有后处理网格或自适应新增实验。']
    (suite.output / 'CORE_REPORT.md').write_text('\n'.join(lines) + '\n')


class CoreSuite(Suite):
    def export_coverage(self):
        super().export_coverage()
        atomic_json(self.output / 'hypotheses.json', {
            'profile': 'core_singletons', 'core': CORE, 'configurations': 9,
            'coverage': 'B0 and each of C1-C8 alone, full Train/Val and one common seed',
            'excluded': 'combinations, secondary factors, tuning, multiple seeds and postprocessing search'})

    def plan(self):
        if 'core' not in self.state['stages']:
            self.register(core_candidates(self.base), 'core')

    def advance(self):
        self.plan()
        ids = [entry['job_id'] for entry in self.state['stages']['core']]
        self.state['stage'] = 'core_train'; self.save()
        if not self.execute(ids):
            return PAUSED
        if any(not self.artifact_exists({'job_id': job, 'kind': 'train'}) for job in ids):
            raise RuntimeError('Some core training runs failed. Inspect train.log/failure.json and resume with --retry-failed.')
        selection = {'selection_split': 'val', 'jobs': ids,
                     'checkpoints': {j: read_json(Path(self.state['jobs'][j]['output']) / 'best.json') for j in ids},
                     'rule': 'All nine ablations predefined; each checkpoint selected only by validation Avg'}
        path = self.output / 'selection.json'
        if path.exists():
            existing = read_json(path)
            if any(existing.get(k) != v for k, v in selection.items()):
                raise RuntimeError('Frozen core selection changed; refusing to mix Test results')
        else:
            atomic_json(path, {**selection, 'frozen_at': time.time()})
        # The shared evaluator requires this artifact even when the explicit
        # policy is no postprocessing; it does not imply a grid was run.
        post = self.output / 'postprocess_frozen.json'
        if not post.exists():
            atomic_json(post, {'mode': 'disabled', 'selection_split': 'none',
                              'parameters': {'background_bias': 0, 'smoothing': 0, 'text_blend': 0},
                              'frozen_at': time.time()})
        elif read_json(post).get('mode') != 'disabled':
            raise RuntimeError('Core suite requires raw predictions without postprocessing')
        self.state['stage'] = 'core_test'; self.save()
        if not self.execute(ids, 'test'):
            return PAUSED
        if any(not self.artifact_exists({'job_id': job, 'kind': 'test'}) for job in ids):
            raise RuntimeError('Some core Test evaluations failed. Resume with --retry-failed after fixing the cause.')
        self.state.update(stage='done', status='complete')
        self.save(); self.export_coverage()
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'configs/server_core.json'))
    parser.add_argument('--data-root'); parser.add_argument('--weights'); parser.add_argument('--output-root')
    parser.add_argument('--gpus', help='Visible GPU indices, e.g. 0 or 0,1')
    parser.add_argument('--budget-hours', type=float)
    parser.add_argument('--epochs', type=int); parser.add_argument('--seed', type=int)
    parser.add_argument('--plan-only', action='store_true'); parser.add_argument('--status', action='store_true')
    parser.add_argument('--retry-failed', action='store_true'); parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    server = load_core_server(args.config, {
        'data_root': args.data_root, 'weights': args.weights, 'output_root': args.output_root,
        'gpu_ids': [int(v) for v in args.gpus.split(',')] if args.gpus else None,
        'wall_budget_hours': args.budget_hours, 'epochs': args.epochs, 'seed': args.seed}, args.smoke)
    output = Path(server['output_root'])
    if args.status:
        state = output / 'suite_state.json'
        print(json.dumps(read_json(state) if state.exists() else {'status': 'not_started'}, ensure_ascii=False, indent=2))
        return 0
    with lock_file(output / 'suite.lock'):
        suite = CoreSuite(server, args.retry_failed)
        suite.plan()
        if args.plan_only:
            print('Planned 9 fixed core configurations: B0 + C1-C8. No adaptive stages.')
            return 0
        old_status = suite.state['status']
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, suite.handler)
        try:
            suite.preflight()
            if old_status == 'complete' and not args.retry_failed:
                suite.state['status'] = 'complete'
                return 0
            return suite.advance()
        except Exception:
            suite.state['status'] = 'failed'
            atomic_json(output / 'suite_failure.json', {'error': traceback.format_exc(), 'time': time.time()})
            raise
        finally:
            suite.save(); suite.export_coverage(); generate_core_report(suite)


if __name__ == '__main__':
    raise SystemExit(main())
