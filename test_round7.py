"""Round seven CPU regression tests for the queue, segment targets and gradients."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from abcd import run_attention_loss, run_distillation_loss, same_run_mask
from layers.temporal_av_attn_layer import TemporalAttentionModule
import run_experiments as runner
from utils.epoch_report import diagnostics


class RoundSevenQueue(unittest.TestCase):
    def test_explicit_round_seven_matches_single_jobs(self):
        groups = ["R7A", "R7B", "R7C", "R7D"]
        with tempfile.TemporaryDirectory(prefix="skel seven ") as tmp:
            root = Path(tmp).resolve()
            (root / "train.py").write_text("""
import os, sys, time
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES'] == '5'
result = Path(sys.argv[sys.argv.index('--result_file') + 1])
with open('busy', 'x'):
    time.sleep(.04)
    result.write_text('{"best_metric": 0.5}')
Path('busy').unlink()
""")
            with patch.object(runner, "ROOT", root), patch.object(runner, "check_environment"), \
                    patch.dict(os.environ, CUDA_VISIBLE_DEVICES="5,7"), \
                    patch.object(sys, "argv", ["runner", *groups, "--output", tmp]), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(), 0)
            folder, = root.glob("ABCD_*")
            plan = json.loads((folder / "plan.json").read_text())
            with (folder / "summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["experiment"] for r in rows], groups)
            self.assertTrue(all((r["status"], r["gpu"]) == ("done", "5") for r in rows))
            for g in groups:
                with patch.object(sys, "argv", ["runner", g.lower()]):
                    one = runner.parse_args()
                self.assertEqual(one.groups, [g])
                self.assertEqual((one.seed, one.epochs, one.batch_size, one.gpus), (54321, 5, 32, 1))
                cmd = runner.build_command(g, folder / g, one)
                self.assertEqual(plan["commands"][g], cmd)
                expected = runner.build_command("AT", folder / g, one)
                expected += ["--train_ce_scale", "6" if g == "R7A" else "4", "--pure_bg_weight", "0.75"]
                if g in ("R7B", "R7D"):
                    expected += ["--run_kd_weight", "0.05"]
                if g in ("R7C", "R7D"):
                    expected += ["--run_attn_weight", "0.01"]
                self.assertEqual(cmd, expected)


class RunSupervision(unittest.TestCase):
    def test_teacher_excludes_self_gaps_and_nonpositive_evidence(self):
        labels = torch.tensor([[0, 0, 2, 0, 0, 2, 2, 1], [2] * 8])
        def scores(margins):
            scores = torch.zeros(2, 8, 3, dtype=torch.double)
            scores.scatter_(-1, ((labels + 1) % 3).unsqueeze(-1), 0.5)
            scores.scatter_(-1, labels.unsqueeze(-1), (0.5 + margins).unsqueeze(-1))
            return scores.requires_grad_()
        teacher = scores(torch.tensor([[-.3, .12, .4, .2, .1, .05, -.3, .3], [.12] * 8],
                                      dtype=torch.double))
        student = scores(torch.tensor([[-.1, -.2, -.2, .13, .02, -.2, -.1, -.4], [.02] * 8],
                                      dtype=torch.double))
        mask = same_run_mask(labels)
        self.assertFalse(mask[0, 0, 3])
        loss, target, margin = run_distillation_loss(teacher, student, labels, mask, 2, .75)
        self.assertFalse(target.requires_grad or margin.requires_grad)
        torch.testing.assert_close(target, torch.tensor(
            [[.12, 0, 0, .1, .15, 0, .05, 0], [.12] * 8], dtype=torch.double))
        # The pause at t=6 in the mixed video contributes at full weight.
        self.assertAlmostEqual(loss.item(), (.22 + .13 + .15 + .75 * 8 * .1) / 14)
        loss.backward()
        self.assertIsNone(teacher.grad)
        grad = student.grad.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(grad, torch.tensor(
            [[-1, 0, 0, 0, -1, 0, -1, 0], [-.75] * 8], dtype=torch.double) / 14)
        torch.testing.assert_close(student.grad.sum(-1), torch.zeros_like(grad))

    def test_attention_kl_averages_only_valid_queries(self):
        labels = torch.tensor([[1, 1, 2, 1, 1, 1], [0, 2, 2, 1, 2, 1]])
        logits = [torch.randn(2, 2, 6, 6, dtype=torch.double, requires_grad=True) for _ in range(2)]
        loss, valid = run_attention_loss(logits, labels, same_run_mask(labels), 2)
        self.assertEqual(valid.tolist(), [[True, True, False, True, True, True], [False] * 6])
        references = []
        for branch in logits:
            for head in branch[0]:
                for run in ([0, 1], [3, 4, 5]):
                    for t in run:
                        p = head[t].softmax(-1)[run]
                        references.append(-(p * len(run)).log().mean())
        expected = torch.stack(references).mean()
        torch.testing.assert_close(loss, expected)
        ref_grads = torch.autograd.grad(expected, logits)
        loss.backward()
        for matrix, ref in zip(logits, ref_grads):
            torch.testing.assert_close(matrix.grad, ref)
            self.assertFalse(matrix.grad[1].any())

    def test_no_eligible_targets_is_differentiable_zero(self):
        labels = torch.tensor([[0, 2, 0, 2], [2, 2, 2, 2]])
        mask = same_run_mask(labels)
        student = torch.randn(2, 4, 3, requires_grad=True)
        logits = [torch.randn(2, 1, 4, 4, requires_grad=True) for _ in range(2)]
        kd, _, _ = run_distillation_loss(torch.zeros_like(student), student, labels, mask, 2, .75)
        kl, _ = run_attention_loss(logits, labels, mask, 2)
        self.assertEqual((kd.item(), kl.item()), (0., 0.))
        (kd + kl).backward()
        for tensor in [student, *logits]:
            self.assertFalse(tensor.grad.any())

    def test_attention_capture_preserves_features_and_reaches_both_branches(self):
        model = TemporalAttentionModule(feat_dim=8, hid_dim=8, d_ff=16, head_num=2,
                                        use_adj_in_attn=True, dropout=0.)
        inputs = (torch.randn(2, 5, 8), torch.randn(2, 5, 8))
        baseline = model(*inputs)
        captured = []
        outputs = model(*inputs, attention_logits=captured)
        self.assertEqual(len(captured), 2)
        for a, b in zip(baseline, outputs):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        labels = torch.tensor([[1, 1, 2, 1, 1], [0, 0, 0, 0, 0]])
        loss, _ = run_attention_loss(captured, labels, same_run_mask(labels), 2)
        loss.backward()
        for branch in (model.a_sa_blocks, model.v_sa_blocks):
            self.assertGreater(branch[0].self_attn.q.weight.grad.norm().item(), 0)
            self.assertGreater(branch[0].loc_adj.w.grad.abs().item(), 0)
        ignored = []
        model.eval()
        model(*inputs, attention_logits=ignored)
        self.assertEqual(ignored, [])

    def test_temporal_diagnostics(self):
        y = np.array([[0, 0, 0, 0], [1, 1, 9, 1], [9, 9, 9, 9]])
        pred = np.array([[0, 9, 0, 0], [1, 1, 1, 1], [9, 9, 9, 9]])
        row = diagnostics(pred, y, 9, np.array(["open", "open", "close"]), np.ones(3), np.ones(3))
        self.assertEqual((row["extra_transitions"], row["extra_bg_fg"], row["missed_transitions"]),
                         (2, 2, 2))
        self.assertEqual((row["full_perfect"], row["pure_perfect"]), (0, 1))
        self.assertEqual(row["unseen_full_fg_avg_pct"], 91.6667)
        self.assertEqual(row["unseen_7to9_avg_pct"], "")


if __name__ == "__main__":
    unittest.main()
