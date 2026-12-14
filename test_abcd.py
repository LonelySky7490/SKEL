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

import torch
from torch import nn
from torch.nn import functional as F

import abcd
import run_experiments as runner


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


class Queue(unittest.TestCase):
    def test_flags(self):
        opts = argparse.Namespace(seed=54321, epochs=5, batch_size=32)
        for name in ("BASE", "A", "B", "C", "D", "AC", "ABCD"):
            cmd = runner.build_command(name, Path("with space"), opts)
            flags = [x for x in cmd if x.startswith("--exp_")]
            expected = [] if name == "BASE" else ["--exp_" + c.lower() for c in name]
            self.assertEqual(flags, expected)
            self.assertNotIn("--resume", cmd)
            self.assertNotIn("--evaluate", cmd)
        for name in ("XX", "AA", "D1", ""):
            with self.assertRaises(argparse.ArgumentTypeError):
                runner.group_name(name)

    def test_queue_with_failed_child_and_spaced_path(self):
        # Substitute a tiny child process. This exercises the scheduler, not training.
        with tempfile.TemporaryDirectory(prefix="abcd test ") as tmp:
            root = Path(tmp)
            (root / "train.py").write_text("""
import pathlib, sys
flag = [s for s in sys.argv if s.startswith('--exp_')]
assert len(flag) == 1
if flag == ['--exp_b']:
    sys.exit(17)
path = pathlib.Path(sys.argv[sys.argv.index('--result_file') + 1])
assert path.parent.name.lower() == flag[0][-1]
print('Evaluation results (acc): 0.6000  (Segment-level F1score): 0.5100  (Event-level F1score): 0.4200')
print('best average result at epoch-0: 0.5100')
print('best model is saved to ', path.parent / 'best.pth.tar')
print('best model is saved to ', path.parent / 'extra.pth.tar')
path.write_text('{"best_metric": 0.51}')
""")
            with patch.object(runner, "ROOT", root), patch.object(runner, "check_environment"), \
                    patch.object(sys, "argv", ["runner", "--output", str(root)]), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(runner.main(), 1)
            folder, = root.glob("ABCD_*")
            with (folder / "summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["experiment"] for r in rows], list("ABCD"))
            self.assertEqual([r["status"] for r in rows], ["done", "failed", "done", "done"])
            self.assertEqual(rows[1]["exit_code"], "17")
            self.assertEqual(rows[2]["checkpoint"], "best.pth.tar")
            self.assertEqual(rows[3]["best_avg_pct"], "51.0000")
            self.assertEqual(rows[3]["event_f1_pct"], "42.00")
            self.assertEqual(len(json.loads((folder / "plan.json").read_text())["commands"]), 4)


if __name__ == "__main__":
    unittest.main()
