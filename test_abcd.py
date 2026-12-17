"""Run 'python -m unittest -v test_abcd' without GPU, media or ImageBind weights."""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import abcd
import run_experiments as runner
from layers.temporal_av_attn_layer import DistanceAdj, TemporalAttentionModule
from utils.epoch_report import save_epoch_report


class Ablations(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(54321)

    def test_A_slice_and_original(self):
        for classes in (47, 68):
            x = torch.randn(classes, 81, 12, requires_grad=True)
            old, _ = abcd.project_prompts(x, 4, nn.Identity())
            torch.testing.assert_close(old, F.normalize(x[:4].transpose(0, 1), dim=-1))
            new, _ = abcd.project_prompts(x, 4, nn.Identity(), fix_axis=True)
            self.assertEqual(new.shape, (classes, 4, 12))
            torch.testing.assert_close(new[22], F.normalize(x[22, :4], dim=-1))
            new[22, :2].sum().backward()
            self.assertEqual(x.grad.abs().sum((1, 2)).nonzero().flatten().tolist(), [22])

    def test_B_eot_kept_padding_ignored(self):
        pool = nn.Sequential(nn.Linear(4, 1), nn.Softmax(dim=0))
        x = torch.randn(77, 3, 4, requires_grad=True)
        eot = torch.tensor([2, 4, 6])
        mask = torch.arange(77)[:, None] > eot[None, :]
        base = abcd.pool_text(x, pool)
        torch.testing.assert_close(base, (x * pool(x)).sum(0))
        masked = abcd.pool_text(x, pool, eot)
        changed = x.detach().clone()
        changed[mask] = 10000
        torch.testing.assert_close(masked, abcd.pool_text(changed, pool, eot))
        masked.sum().backward()
        self.assertTrue((x.grad[mask] == 0).all())
        self.assertTrue((x.grad[eot, torch.arange(3)].abs().sum(-1) > 0).all())

    def test_C_only_full_foreground(self):
        x = torch.randn(47, 81, 8, requires_grad=True)
        old, full = abcd.project_prompts(x, 4, nn.Identity(), full_fg=True)
        torch.testing.assert_close(old, abcd.project_prompts(x, 4, nn.Identity())[0])
        labels = torch.tensor([22, 7, 46])
        mask = torch.tensor([[1] * 10, [1, 0] * 5, [0] * 10])
        v, a = [torch.randn(3, 8, requires_grad=True) for _ in range(2)]
        loss = abcd.full_foreground_pull(full, labels, mask, 46, v, a)
        expected = 2 - F.cosine_similarity(x[22, 0], v[0], dim=0) - F.cosine_similarity(x[22, 1], a[0], dim=0)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNone(v.grad)
        self.assertIsNone(a.grad)
        self.assertEqual(x.grad.abs().sum((1, 2)).nonzero().flatten().tolist(), [22])
        self.assertEqual(abcd.full_foreground_pull(full, labels, mask * 0, 46, v, a).item(), 0)
        aligned, extra = abcd.project_prompts(x, 4, nn.Identity(), fix_axis=True, full_fg=True)
        self.assertIs(aligned, extra)

    def test_D_signed_and_original(self):
        a = torch.tensor([-.20, .12, .0, -.2], requires_grad=True)
        v = torch.tensor([-.15, .12, .0, .2], requires_grad=True)
        torch.testing.assert_close(abcd.fuse_similarities(a, v), (a * v).relu().sqrt())
        z = abcd.fuse_similarities(a, v, signed=True)
        torch.testing.assert_close(z, torch.tensor([-.1875, .12, 0, -.10]))
        z.sum().backward()
        for grad in (a.grad, v.grad):
            self.assertTrue(torch.isfinite(grad).all())

    def test_T_distance_and_gradient(self):
        adj = DistanceAdj(sigma=0.6, bias=0.2)
        bias = adj(2, 10, 3)
        pos = torch.arange(10, dtype=torch.float32).reshape(-1, 1)
        original = torch.exp(-(0.6 * torch.cdist(pos, pos, p=1).square() - 0.2).abs())
        torch.testing.assert_close(bias, original.expand(2, 3, 10, 10))
        bias[0, 0, 1, 2].backward()
        self.assertNotEqual(adj.w.grad.item(), 0)
        self.assertNotEqual(adj.b.grad.item(), 0)

    def test_T_temporal_order_and_both_modalities(self):
        def make(use_distance):
            return TemporalAttentionModule(feat_dim=8, hid_dim=4, d_ff=16, dropout=0,
                                           use_adj_in_attn=use_distance, use_mask_in_attn=False)

        old, new = make(False), make(True)
        new.load_state_dict(old.state_dict())
        audio, vision = torch.randn(2, 10, 8), torch.randn(2, 10, 8)
        perm = torch.tensor([3, 7, 2, 8, 1, 5, 4, 0, 6, 9])
        for model in (old, new):
            out = model.eval()(audio, vision)
            shuffled = model(audio[:, perm], vision[:, perm])
            for x, y in zip(out, shuffled):
                if model is old:
                    torch.testing.assert_close(x[:, perm], y)
                else:
                    self.assertGreater((x[:, perm] - y).abs().max().item(), 1e-4)
        loss = sum(z[..., 0].sum() for z in new.train()(audio, vision))
        loss.backward()
        for blocks in (new.a_sa_blocks, new.v_sa_blocks):
            self.assertGreater(blocks[0].loc_adj.w.grad.abs().item(), 0)

    def test_H_weights_for_foreground_background_and_mixed(self):
        labels = torch.tensor([[1] * 10, [2] * 10, [1, 2] * 5])
        # Index 4 has high CE from two competing classes, but a lower maximum
        # competitor margin than indices 1 and 8. The true class is never a rival.
        x = torch.zeros(3, 10, 3)
        x[:, 1, 0], x[:, 8, 0], x[:, 4, :] = 0.8, 0.7, 0.6
        x.scatter_(2, labels.unsqueeze(-1), 0.3)
        x.requires_grad_()
        before = x.detach().clone()
        expected_weights = torch.full_like(labels, 0.10, dtype=x.dtype)
        expected_weights[:2] = 0.085
        expected_weights[:2, [1, 8]] = 0.16
        ce = F.cross_entropy(x.transpose(1, 2), labels, reduction="none")
        expected = (ce * expected_weights).sum(dim=1).mean()
        actual = abcd.hard_two_cross_entropy(x, labels)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, x)[0],
                                   torch.autograd.grad(expected, x)[0])
        torch.testing.assert_close(x.detach(), before)

    def test_H_mixed_only_matches_base(self):
        x = torch.randn(2, 10, 47, requires_grad=True)
        labels = torch.tensor([[46, 0] * 5, [1, 46] * 5])
        base = F.cross_entropy(x.transpose(1, 2), labels)
        changed = abcd.hard_two_cross_entropy(x, labels)
        torch.testing.assert_close(base, changed)
        torch.testing.assert_close(torch.autograd.grad(base, x)[0], torch.autograd.grad(changed, x)[0])


class Diagnostics(unittest.TestCase):
    def test_epoch_reports_keep_total_and_match_video_ids(self):
        # First video has one internal error. Second is all background with
        # one false alarm. Third has two singleton events and a filled pause.
        ids = np.array(["one", "two", "three"])
        bg = 67
        truth = np.array([[3] * 10, [bg] * 10, [2, bg, 2] + [bg] * 7])
        pred = truth.copy()
        pred[0, 5], pred[1, 6], pred[2, 1] = bg, 4, 2
        meta = {"vid_name": ["two", "three", "one"], "cls_type": ["open", "close", "open"]}
        data = (ids, pred, truth, np.zeros_like(pred, dtype=float),
                np.array([.4, .5, .6]), np.array([.3, .4, .5]))
        batches = [tuple(x[part] for x in data) for part in (slice(0, 2), slice(2, 3))]
        with tempfile.TemporaryDirectory() as tmp:
            for epoch in (1, 2):
                save_epoch_report(tmp, epoch, batches, meta, bg, (.9, .525, .425))
            with (Path(tmp) / "epoch_metrics.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["epoch"] for r in rows], ["1", "2"])
            row = rows[0]
            self.assertAlmostEqual(float(row["avg_pct"]), 100 * (.9 + .525 + .425) / 3)
            self.assertEqual(int(row["fg_one_second_holes"]), 1)
            for key in ("singleton_recall_pct", "pure_bg_false_alarm_pct", "one_second_pause_filled_pct"):
                self.assertEqual(float(row[key]), 100.0)
            self.assertEqual(float(row["seen_event_f1_pct"]), 50.0)
            self.assertEqual(float(row["unseen_event_f1_pct"]), 35.0)
            with np.load(Path(tmp) / "predictions_01.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["vid_name"], ids)
                np.testing.assert_array_equal(saved["cls_type"], ["open", "open", "close"])
                np.testing.assert_array_equal(saved["pred"], pred)


class Queue(unittest.TestCase):
    def test_flags(self):
        opts = argparse.Namespace(seed=54321, epochs=5, batch_size=32)
        for name in ("BASE", "A", "B", "C", "D", "AC", "ABCD", "AT", "AH", "ATH"):
            cmd = runner.build_command(name, Path("with space"), opts)
            flags = [x for x in cmd if x.startswith("--exp_")]
            expected = [] if name == "BASE" else ["--exp_" + c.lower() for c in name]
            self.assertEqual(flags, expected)
            self.assertNotIn("--resume", cmd)
            self.assertNotIn("--evaluate", cmd)
        for name in ("XX", "AA", "D1", "", "T", "H", "ATC", "ATHD"):
            with self.assertRaises(argparse.ArgumentTypeError):
                runner.group_name(name)

    def test_round_two_explicit_queue_and_single_runs(self):
        expected = {"AT": ["--exp_a", "--exp_t"], "AH": ["--exp_a", "--exp_h"],
                    "ATH": ["--exp_a", "--exp_t", "--exp_h"], "AC": ["--exp_a", "--exp_c"]}
        with patch.object(sys, "argv", ["runner", *expected]):
            defaults = runner.parse_args()
        self.assertEqual(defaults.groups, list(expected))
        self.assertEqual((defaults.seed, defaults.epochs, defaults.batch_size), (54321, 5, 32))
        base = runner.build_command("BASE", Path("output"), defaults)
        for option, value in {"--seed": "54321", "--n_epoch": "5", "--lr": "2e-5",
                              "--train_batch_size": "32", "--val_batch_size": "32",
                              "--test_batch_size": "32", "--test_strategy_type": "v1",
                              "--clip_gradient": "0.8", "--num_clusters": "10",
                              "--center_dropout": "0.7", "--manifold_token_num": "4"}.items():
            self.assertEqual(base[base.index(option) + 1], value)
        for name, flags in expected.items():
            with patch.object(sys, "argv", ["runner", name.lower()]):
                single = runner.parse_args()
            self.assertEqual(single.groups, [name])
            self.assertEqual(runner.build_command(name, Path("output"), single), base + flags)

    def test_queue_with_failed_child_and_spaced_path(self):
        # Substitute a tiny child process. This exercises the scheduler, not training.
        with tempfile.TemporaryDirectory(prefix="abcd test ") as tmp:
            root = Path(tmp)
            (root / "train.py").write_text("""
import pathlib, sys
flag = [s for s in sys.argv if s.startswith('--exp_')]
path = pathlib.Path(sys.argv[sys.argv.index('--result_file') + 1])
assert path.parent.name.lower() == ''.join(x[-1] for x in flag)
if flag == ['--exp_a', '--exp_h']:
    sys.exit(17)
print('Evaluation results (acc): 0.6000  (Segment-level F1score): 0.5100  (Event-level F1score): 0.4200')
print('best average result at epoch-0: 0.5100')
print('best model is saved to ', path.parent / 'best.pth.tar')
print('best model is saved to ', path.parent / 'extra.pth.tar')
path.write_text('{"best_metric": 0.51}')
""")
            with patch.object(runner, "ROOT", root), patch.object(runner, "check_environment"), \
                    patch.object(sys, "argv", ["runner", "AT", "AH", "ATH", "AC", "--output", str(root)]), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(runner.main(), 1)
            folder, = root.glob("ABCD_*")
            with (folder / "summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["experiment"] for r in rows], ["AT", "AH", "ATH", "AC"])
            self.assertEqual([r["status"] for r in rows], ["done", "failed", "done", "done"])
            self.assertEqual(rows[1]["exit_code"], "17")
            self.assertEqual(rows[2]["checkpoint"], "best.pth.tar")
            self.assertEqual(rows[3]["best_avg_pct"], "51.0000")
            self.assertEqual(rows[3]["event_f1_pct"], "42.00")
            self.assertEqual(len(json.loads((folder / "plan.json").read_text())["commands"]), 4)


if __name__ == "__main__":
    unittest.main()
