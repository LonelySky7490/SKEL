"""CPU checks for the four third-round experiments and their diagnostics."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from abcd import foreground_av_contrast, peer_support, training_schedule
import run_experiments as runner
from utils.epoch_report import save_epoch_report, score_evidence


class ThirdRound(unittest.TestCase):
    def test_queue_changes_only_the_declared_flags(self):
        flags = {"ATC10": ["--exp_c", "--full_fg_weight", "0.10"], "ATLR": ["--exp_lr"],
                 "ATV": ["--exp_v"], "ATX": ["--exp_x"]}
        with patch.object(sys, "argv", ["runner", *flags]):
            opts = runner.parse_args()
        self.assertEqual(opts.groups, list(flags))
        self.assertEqual((opts.gpus, opts.batch_size, opts.epochs, opts.seed), (1, 32, 5, 54321))
        ref = runner.build_command("AT", Path("output"), opts)
        self.assertEqual(ref[-2:], ["--exp_a", "--exp_t"])
        for group, additions in flags.items():
            with patch.object(sys, "argv", ["runner", "--gpus", "2", group.lower()]):
                single = runner.parse_args()
            self.assertEqual(single.groups, [group])
            self.assertEqual(runner.build_command(group, Path("output"), single), ref + additions)
        for old in ("C", "AC"):
            self.assertNotIn("--full_fg_weight", runner.build_command(old, Path("output"), opts))

    def test_atlr_changes_only_the_last_two_epochs(self):
        for early in (False, True):
            optimizer = torch.optim.Adam([torch.nn.Parameter(torch.ones(1))], lr=2e-5)
            scheduler = training_schedule(optimizer, early)
            used = []
            for _ in range(5):
                used.append(optimizer.param_groups[0]["lr"])
                optimizer.step()
                scheduler.step()
            self.assertEqual(used, [2e-5] * 3 + [5e-6 if early else 2e-5] * 2)

    def test_vote_majority_excludes_current_second_and_other_videos(self):
        for classes in (47, 68):
            bg = classes - 1
            x = torch.zeros(2, 10, classes)
            x[0, :5, 2] = 1
            x[0, 5:, bg] = 1
            x[0, 5, 2] = 0.98
            x[1, :, bg] = 1
            x.requires_grad_()
            out = peer_support(x, bg)
            # A supporting second sees just four other votes. The weak miss sees five.
            torch.testing.assert_close(out[0, :5], x[0, :5])
            self.assertEqual(out[0, 5].argmax().item(), 2)
            self.assertEqual(out[0, 6].argmax().item(), bg)
            torch.testing.assert_close(out[1], x[1])
            torch.testing.assert_close(out[..., bg], x[..., bg])
            torch.testing.assert_close(out[:1], peer_support(x[:1], bg))
            self.assertLessEqual((out - x).max().item(), 0.150001)
            out[0, 5, 2].backward()
            self.assertGreater(x.grad[0, :5].abs().sum().item(), 0)
            self.assertEqual(x.grad[1].abs().sum().item(), 0)
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_vote_ties_missing_majority_and_single_time_step(self):
        x = torch.zeros(3, 10, 4)
        x[0, :4, 1] = 1
        x[1, :, 1:3] = 1
        torch.testing.assert_close(peer_support(x, 3), x)
        torch.testing.assert_close(peer_support(x[:, :1], 3), x[:, :1])

    def test_x_bidirectional_cross_class_negatives_only(self):
        torch.manual_seed(54321)
        a, v = [torch.randn(4, 10, 8, requires_grad=True) for _ in range(2)]
        labels = torch.tensor([[1, 46] * 5, [1] * 10, [2] * 10, [46] * 10])
        cats = torch.tensor([1, 1, 2, 46])
        loss = foreground_av_contrast(a, v, labels, cats, 46)
        def pooled(f):
            return F.normalize(torch.stack([f[0, ::2].mean(0), f[1].mean(0), f[2].mean(0)]), dim=-1)
        s = pooled(a) @ pooled(v).T / 0.07
        expected = []
        for m in (s, s.T):
            for i, use in enumerate(([0, 2], [1, 2], [0, 1, 2])):
                expected.append(m[i, use].logsumexp(0) - m[i, i])
        torch.testing.assert_close(loss, torch.stack(expected).mean())
        loss.backward()
        for grad in (a.grad, v.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(grad[labels == 46].abs().sum().item(), 0)
            self.assertGreater(grad[labels != 46].abs().sum().item(), 0)

    def test_x_degenerate_batches_are_exact_zero(self):
        for cls, n in ((46, 3), (2, 4), (7, 1)):
            audio, vision = [torch.randn(n, 10, 8, requires_grad=True) for _ in range(2)]
            labels = torch.full((n, 10), cls)
            loss = foreground_av_contrast(audio, vision, labels, labels[:, 0], 46)
            self.assertEqual(loss.item(), 0.)
            loss.backward()
            for grad in (audio.grad, vision.grad):
                self.assertEqual(grad.abs().sum().item(), 0.)

    def test_diagnostic_scores_and_vote_counts_do_not_modify_predictions(self):
        raw = torch.tensor([[[.91, .2, 1.], [.91, .1, 1.], [1., .2, .5]]])
        adjusted = raw.clone()
        adjusted[0, :2, 0] = 1.02
        before = adjusted.clone()
        target = torch.tensor([[0, 2, 1]])
        evidence = score_evidence(adjusted, target, 2, raw)
        torch.testing.assert_close(adjusted, before)
        np.testing.assert_allclose(evidence["true_score"], [[1.02, 1., .2]])
        np.testing.assert_allclose(evidence["best_other_fg_score"], [[.2, 1.02, 1.]])
        np.testing.assert_allclose(evidence["bg_score"], [[1., 1., .5]])
        self.assertNotIn("pre_vote_pred", score_evidence(adjusted, target, 2))
        arrays = (np.array(["id"]), adjusted.argmax(-1).numpy(), target.numpy(),
                  np.zeros((1, 3)), np.array([0.3]), np.array([0.4]))
        with tempfile.TemporaryDirectory() as tmp:
            save_epoch_report(tmp, 1, [arrays], {"vid_name": ["id"], "cls_type": ["open"]},
                              2, (.5, .3, .4), [evidence])
            with (Path(tmp) / "epoch_metrics.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual([int(row[k]) for k in ("vote_changed", "vote_fixed", "vote_broken")],
                             [2, 1, 1])
            self.assertAlmostEqual(float(row["avg_pct"]), 40.)
            self.assertEqual(float(row["fg_wrong_class_pct"]), 50.)
            self.assertEqual(float(row["bg_to_fg_pct"]), 100.)
            with np.load(Path(tmp) / "predictions_01.npz", allow_pickle=False) as saved:
                for key, value in evidence.items():
                    np.testing.assert_array_equal(saved[key], value)


if __name__ == "__main__":
    unittest.main()
