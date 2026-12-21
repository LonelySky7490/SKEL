"""Fourth-round regression tests. No CUDA, ImageBind weights or media required."""
import csv
import itertools
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import one_hot

from abcd import boundary_margin, guard_background, path_support, peer_support, vote_stages
import run_experiments as runner
from utils.epoch_report import save_epoch_report, score_evidence


class FourthRound(unittest.TestCase):
    def test_queue_one_change_per_group(self):
        variants = {"ATVN": [], "ATVNE": ["--exp_edge"], "ATVNS": ["--exp_student"],
                    "ATVNP": ["--exp_path"]}
        with patch.object(sys, "argv", ["runner", *variants]):
            args = runner.parse_args()
        self.assertEqual(args.groups, list(variants))
        self.assertEqual((args.gpus, args.seed, args.epochs, args.batch_size), (1, 54321, 5, 32))
        target = Path("training results")
        ref = runner.build_command("ATV", target, args)
        self.assertEqual(ref[-3:], ["--exp_a", "--exp_t", "--exp_v"])
        for group, extra in variants.items():
            with patch.object(sys, "argv", ["runner", group.lower()]):
                single = runner.parse_args()
            self.assertEqual(single.groups, [group])
            self.assertEqual(runner.build_command(group, target, single), ref + ["--exp_n"] + extra)
        with patch.object(sys, "argv", ["runner", "ATVN", "--seed", "123"]):
            cmd = runner.build_command("ATVN", target, runner.parse_args())
        self.assertEqual(cmd[cmd.index("--seed")+1], "123")

    def test_guard_preserves_short_holes_but_stops_nonlocal_expansion(self):
        # Nine-second peer majority in favor of class 1, with weak background
        # leaders at t=0,1,6,7,8. The first and middle lack a supporting neighbor.
        for n in (47, 68):
            bg = n - 1
            seq = torch.tensor([[bg, bg, 1, 1, 1, 1, bg, bg, bg, 1],
                                [1, 1, 1, 1, bg, 1, 1, 1, 1, 1]])
            raw = one_hot(seq, n).float()
            raw[..., 1].clamp_(min=.99)
            raw.requires_grad_()
            final, voted, guarded = vote_stages(raw, bg, local=True)
            self.assertTrue((voted.argmax(-1) == 1).all())
            expected = torch.ones_like(seq)
            expected[0, [0, 7]] = bg
            self.assertTrue(torch.equal(final.argmax(-1), expected))
            torch.testing.assert_close(guarded, final)
            torch.testing.assert_close(voted, peer_support(raw, bg))
            torch.testing.assert_close(final[0, [0, 7]], raw[0, [0, 7]])
            torch.testing.assert_close(final.flip(1), vote_stages(raw.flip(1), bg, local=True)[0])
            final[0, 1, 1].backward()
            self.assertTrue(torch.isfinite(raw.grad).all())
            self.assertGreater(raw.grad[0, 2:, :].abs().sum().item(), 0.)
            self.assertEqual(raw.grad[1].abs().sum().item(), 0.)

    def test_guard_is_class_specific_and_never_changes_foreground_leaders(self):
        x = one_hot(torch.tensor([[0, 2, 2, 1, 0]]), 3).float()
        voted = x + torch.tensor([.11, .13, 0.])
        out = guard_background(x, voted, 2)
        torch.testing.assert_close(out[0, [0, 3, 4]], voted[0, [0, 3, 4]])
        torch.testing.assert_close(out[0, 1:3], torch.tensor([[.11, 0., 1.], [0., .13, 1.]]))

    def test_boundary_penalizes_both_directions_and_only_the_boundary_class(self):
        y = torch.tensor([[2, 1, 1, 2, 2, 2]])
        x = torch.zeros(1, 6, 3, requires_grad=True)
        loss = boundary_margin(x, y, 2)
        self.assertAlmostEqual(loss.item(), .1)
        loss.backward()
        torch.testing.assert_close(x.grad[0, :, 1], torch.tensor([.5, -.5, -.5, .5, 0, 0]))
        torch.testing.assert_close(x.grad[0, :, 2], -x.grad[0, :, 1])
        self.assertEqual(x.grad[0, :, 0].abs().sum().item(), 0.)
        self.assertEqual(boundary_margin(one_hot(y, 3).float(), y, 2).item(), 0.)

    def test_no_boundary_zero_loss_and_gradient(self):
        y = torch.tensor([[1, 1, 1], [2, 2, 2], [0, 1, 0]])
        x = torch.randn(3, 3, 3, requires_grad=True)
        loss = boundary_margin(x, y, 2)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertEqual(x.grad.abs().sum().item(), 0.)

    def test_path_max_marginals_equal_exhaustive_sequences(self):
        # Enumerate every short sequence with <= 1 distinct foreground class.
        # Include the all-background path, ends, interruptions and an interior bg ID.
        torch.manual_seed(42)
        for bg in (1, 3):
            x = torch.rand(2, 5, 4, dtype=torch.double) * .25
            best = torch.full_like(x, -torch.inf)
            for seq in itertools.product(range(4), repeat=5):
                if len(set(seq) - {bg}) > 1:
                    continue
                switches = sum(u != v for u, v in zip(seq, seq[1:]))
                values = x[:, range(5), list(seq)]
                context = values.sum(1, keepdim=True) - values - .06 * switches
                best[:, range(5), list(seq)] = torch.maximum(best[:, range(5), list(seq)], context)
            expected = x + .5 * (best - best[..., bg:bg+1]).clamp(-.12, .12)
            torch.testing.assert_close(path_support(x, bg), expected, rtol=0., atol=1e-12)

    def test_path_no_batch_leakage_bounded_and_finite(self):
        for n in (47, 68):
            bg = n - 1
            x = torch.rand(3, 10, n, requires_grad=True)
            z, voted, guarded = vote_stages(x, bg, local=True, path=True)
            torch.testing.assert_close(z, path_support(guarded, bg))
            torch.testing.assert_close(z[:1], vote_stages(x[:1], bg, local=True, path=True)[0])
            torch.testing.assert_close(z[..., bg], x[..., bg])
            self.assertLessEqual((z-guarded).abs().max().item(), .060001)
            torch.testing.assert_close(path_support(x[:, :1], bg), x[:, :1])
            torch.testing.assert_close(voted, peer_support(x, bg))
            z[0].square().sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad[0].abs().sum().item(), 0.)
            self.assertEqual(x.grad[1:].abs().sum().item(), 0.)

    def test_diagnostics_keep_each_stage_separate(self):
        scores = lambda ids: one_hot(torch.tensor([ids]), 3).float()
        raw = scores([2, 2, 1, 2])
        voted = scores([1, 1, 1, 1])
        guarded = scores([2, 1, 1, 1])
        final = scores([2, 1, 1, 2])
        labels = torch.tensor([[2, 1, 1, 1]])
        evidence = score_evidence(final, labels, 2, raw, voted, guarded)
        batch = (np.array(["sample"]), final.argmax(-1).numpy(), labels.numpy(),
                 np.zeros((1, 4)), np.array([.4]), np.array([.5]))
        with tempfile.TemporaryDirectory() as path:
            save_epoch_report(path, 1, [batch], {"vid_name": ["sample"], "cls_type": ["open"]},
                              2, (.75, .4, .5), [evidence])
            with (Path(path)/"epoch_metrics.csv").open() as f:
                row = next(csv.DictReader(f))
            for key, counts in (("vote", [1, 1, 0]), ("guard", [1, 1, 0]), ("path", [1, 0, 1])):
                self.assertEqual([int(row[key+"_"+k]) for k in ("changed", "fixed", "broken")], counts)
            self.assertEqual(int(row["event_videos_hit"]), 1)
            with np.load(Path(path)/"predictions_01.npz", allow_pickle=False) as d:
                np.testing.assert_array_equal(d["atv_pred"], voted.argmax(-1).numpy())
                np.testing.assert_array_equal(d["atvn_pred"], guarded.argmax(-1).numpy())


if __name__ == "__main__":
    unittest.main()
