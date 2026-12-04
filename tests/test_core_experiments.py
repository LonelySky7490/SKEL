import json
from pathlib import Path

import pytest

from scripts.core_experiments import CoreSuite, core_candidates, load_core_server
from skel_exp.catalog import CORE
from skel_exp.storage import atomic_json, code_fingerprint, read_json

ROOT = Path(__file__).resolve().parents[1]


def server(tmp_path):
    return load_core_server(ROOT / 'configs/server_core.json', {'output_root': str(tmp_path)})


def test_nine_configs_are_exact_single_factor_full_data_ablation(tmp_path):
    suite = CoreSuite(server(tmp_path)); suite.plan()
    entries = suite.state['stages']['core']
    assert len(entries) == len(suite.state['jobs']) == 9
    baseline = entries[0]['config']
    assert baseline['epochs'] == 10 and baseline['seed'] == 54321
    assert baseline['train_fraction'] == baseline['val_fraction'] == 1
    for entry, (name, changes) in zip(entries[1:], CORE.items()):
        assert entry['factors'] == [name]
        actual = {k: v for k, v in entry['config'].items() if v != baseline[k]}
        assert actual == changes
    assert read_json(tmp_path / 'hypotheses.json')['configurations'] == 9


def test_core_entry_does_not_change_full_suite_fingerprint():
    assert code_fingerprint(ROOT) == read_json(ROOT / 'DELIVERY_MANIFEST.json')['code_hash']


def test_resume_allows_resource_changes_but_rejects_scientific_changes(tmp_path):
    initial = server(tmp_path)
    suite = CoreSuite(initial); suite.plan()
    resumed = CoreSuite({**initial, 'gpu_ids': [0, 1], 'wall_budget_hours': 120})
    assert len(resumed.state['jobs']) == 9
    with pytest.raises(RuntimeError, match='protocol changed'):
        CoreSuite({**initial, 'seed': 12345})
    with pytest.raises(RuntimeError, match='protocol changed'):
        CoreSuite({**initial, 'core_entry_sha256': 'changed'})


def test_base_overrides_cannot_destroy_the_single_factor_control(tmp_path):
    cfg = read_json(ROOT / 'configs/server_core.json')
    cfg['base_overrides']['fusion'] = 'rectified'
    path = tmp_path / 'invalid.json'; atomic_json(path, cfg)
    with pytest.raises(ValueError, match='cannot override core factors'):
        load_core_server(path)
    with pytest.raises(ValueError, match='At least two epochs'):
        load_core_server(ROOT / 'configs/server_core.json', {'epochs': 1})


def test_core_stage_order_is_fixed_and_test_is_frozen_first(tmp_path, monkeypatch):
    suite = CoreSuite(server(tmp_path)); suite.plan()
    observed = []
    def execute(ids, kind='train'):
        observed.append(kind)
        if kind == 'train':
            for job_id in ids:
                job = suite.state['jobs'][job_id]
                atomic_json(Path(job['output']) / 'best.json', {'identity': job_id})
                job['status'] = 'complete'
        else:
            assert read_json(tmp_path / 'selection.json')['jobs'] == ids
            assert read_json(tmp_path / 'postprocess_frozen.json')['mode'] == 'disabled'
        return True
    monkeypatch.setattr(suite, 'execute', execute)
    monkeypatch.setattr(suite, 'artifact_exists', lambda _: True)
    assert suite.advance() == 0
    assert observed == ['train', 'test']
    assert suite.state['status'] == 'complete'
    assert list(suite.state['stages']) == ['core']


def test_budget_pause_is_preserved_without_starting_test(tmp_path, monkeypatch):
    suite = CoreSuite(server(tmp_path)); suite.plan()
    observed = []
    def execute(ids, kind='train'):
        observed.append(kind); suite.state['status'] = 'budget_paused'
        return False
    monkeypatch.setattr(suite, 'execute', execute)
    assert suite.advance() == 75
    assert observed == ['train'] and not (tmp_path / 'selection.json').exists()


def test_smoke_covers_all_nine_but_uses_separate_output():
    cfg = load_core_server(ROOT / 'configs/server_core.json', smoke=True)
    assert cfg['output_root'].endswith('/experiments/core_smoke')
    assert cfg['synthetic'] and cfg['epochs'] == 2
    assert len(core_candidates(CoreSuite(cfg).base)) == 9
