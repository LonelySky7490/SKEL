"""Regression tests for the AT classification experiments. No CUDA or media required."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from abcd import scaled_event_cross_entropy
import run_experiments as runner


EXTRAS = {
    "AT": [],
    "AT-S4": ["--train_ce_scale", "4"],
    "AT-BG": ["--pure_bg_weight", "0.75"],
    "AT-S4-BG": ["--train_ce_scale", "4", "--pure_bg_weight", "0.75"],
}


class RoundSixQueue(unittest.TestCase):
    def test_independent_commands_match_explicit_queue(self):
        with patch.object(sys, "argv", ["runner", *EXTRAS]):
            opts = runner.parse_args()
        self.assertEqual(opts.groups, list(EXTRAS))
        self.assertEqual((opts.gpus, opts.seed, opts.epochs, opts.batch_size), (1, 54321, 5, 32))
        target = Path("output with spaces")
        base = runner.build_command("AT", target, opts)
        self.assertEqual(base[base.index("--exp_a"):], ["--exp_a", "--exp_t"])
        expected = {"--lr": "2e-5", "--n_epoch": "5", "--seed": "54321",
                    "--train_batch_size": "32", "--val_batch_size": "32",
                    "--test_batch_size": "32", "--val_data_type": "total",
                    "--test_data_type": "total", "--test_strategy_type": "v1",
                    "--clip_gradient": "0.8", "--num_clusters": "10",
                    "--center_dropout": "0.7", "--manifold_token_num": "4"}
        for flag, val in expected.items():
            self.assertEqual(base[base.index(flag) + 1], val)
        for group, extra in EXTRAS.items():
            with self.subTest(group=group), patch.object(sys, "argv", ["runner", group.lower()]):
                single = runner.parse_args()
                self.assertEqual(single.groups, [group])
                for args in (opts, single):
                    self.assertEqual(runner.build_command(group, target, args), base + extra)

    def test_shell_preview_uses_only_first_visible_gpu(self):
        env = dict(os.environ, PYTHON=sys.executable, CUDA_VISIBLE_DEVICES="5,2")
        proc = subprocess.run(["bash", "run_abcd.sh", *EXTRAS, "--dry-run"], cwd=runner.ROOT, env=env,
                              capture_output=True, text=True, timeout=30, check=True)
        commands = [line for line in proc.stdout.splitlines() if line.startswith("[")]
        self.assertEqual(len(commands), 4)
        for (group, extra), line in zip(EXTRAS.items(), commands):
            self.assertTrue(line.startswith(f"[{group}, GPU 5] "))
            self.assertTrue(line.endswith(" ".join(["--exp_a", "--exp_t", *extra])))


class ClassificationLoss(unittest.TestCase):
    def test_mixed_batch_loss_and_gradients(self):
        # Background is ID 1, deliberately not last. Row 2 has a real pause.
        scores = torch.rand((3, 4, 5), generator=torch.Generator().manual_seed(23),
                            dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([[1, 1, 1, 1], [4, 1, 1, 4], [2, 2, 2, 2]])
        original = scores.detach().clone()
        for s in (1., 4., 6.):
            for w in (1., .75):
                with self.subTest(scale=s, weight=w):
                    loss = scaled_event_cross_entropy(scores, labels, 1, scale=s, pure_bg_weight=w)
                    logp = (s * scores).log_softmax(dim=-1)
                    per_clip = -logp.gather(-1, labels.unsqueeze(-1)).mean(dim=(1, 2))
                    ref = (w * per_clip[0] + per_clip[1] + per_clip[2]) / ((w + 2) * s)
                    torch.testing.assert_close(loss, ref)
                    # Division by s cancels the constant factor in the score gradient.
                    expected = logp.exp() - F.one_hot(labels, num_classes=5)
                    expected[0] *= w
                    grad, = torch.autograd.grad(loss, scores)
                    torch.testing.assert_close(grad, expected / (4 * (w + 2)))
                    torch.testing.assert_close(scores, original, rtol=0, atol=0)

    def test_uniform_video_weights_cancel(self):
        scores = torch.rand(2, 10, 47, requires_grad=True)
        for label in (46, 3):
            labels = torch.full((2, 10), label)
            for s in (1., 4., 6.):
                loss = scaled_event_cross_entropy(scores, labels, 46, scale=s, pure_bg_weight=.75)
                ref = F.cross_entropy(scores.transpose(1, 2) * s, labels) / s
                torch.testing.assert_close(loss, ref)
                torch.testing.assert_close(torch.autograd.grad(loss, scores)[0],
                                           torch.autograd.grad(ref, scores)[0])


if __name__ == "__main__":
    unittest.main()
