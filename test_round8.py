"""Independent round-eight CLI, scoring, objectives, and offline diagnostics."""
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
import torch.nn.functional as F

from abcd import run_distillation_loss, same_run_mask, scaled_event_cross_entropy
import round8
import run_experiments as runner
from utils.epoch_report import competition_diagnostics


GROUPS = ["R8B", "R8D", "R8C", "R8A", "R8E"]


class Queue(unittest.TestCase):
    def test_explicit_serial_and_standalone_commands(self):
        with tempfile.TemporaryDirectory(prefix="skel eight ") as tmp:
            path = Path(tmp).resolve()
            (path / "train.py").write_text("""
import os, sys, time
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES'] == '3'
with open('busy', 'x'):
    time.sleep(.05)
    Path(sys.argv[sys.argv.index('--result_file')+1]).write_text('{"best_metric": 0.5}')
Path('busy').unlink()
""")
            with patch.object(runner, "ROOT", path), patch.object(runner, "check_environment"), \
                    patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,7"), \
                    patch.object(sys, "argv", ["runner", *GROUPS, "--output", tmp]), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(), 0)
            folder, = path.glob("ABCD_*")
            plan = json.loads((folder / "plan.json").read_text())
            with (folder / "summary.csv").open() as f:
                results = list(csv.DictReader(f))
            self.assertEqual(list(plan["commands"]), GROUPS)
            self.assertEqual([r["experiment"] for r in results if r["status"] == "done"], GROUPS)
            self.assertEqual(plan["devices"], ["3"])
            for g in GROUPS:
                with patch.object(sys, "argv", ["runner", g.lower()]):
                    args = runner.parse_args()
                self.assertEqual((args.groups, args.epochs, args.batch_size, args.seed, args.gpus),
                                 ([g], 5, 32, 54321, 1))
                cmd = runner.build_command(g, folder / g, args)
                self.assertNotIn("--resume", cmd)
                self.assertEqual(cmd, plan["commands"][g])
                self.assertEqual(cmd, runner.build_command("AT-S4-BG", folder / g, args) + ["--round8", g])
                start = 4 if g == "R8E" else 2
                self.assertEqual([round8.active(g, i) for i in range(1, 6)],
                                 [None] * (start-1) + [g] * (6-start))

    def test_retest_summary_and_group_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            (path / "R8D").mkdir()
            ckpt = path / "R8D" / "task_R8D_epoch02.pth.tar"
            ckpt.touch()
            (path / "summary.csv").write_text(
                "experiment,status,checkpoint\nR8D,done," + ckpt.name + "\n")
            for source in (path, ckpt):
                with patch.object(sys, "argv", ["runner", "R8D", "--evaluate", str(source)]):
                    args = runner.parse_args()
                cmd = runner.build_command("R8D", path, args)
                self.assertIn("--evaluate", cmd)
                self.assertNotIn("--result_file", cmd)
                self.assertEqual(cmd[cmd.index("--resume")+1], str(ckpt))
                with self.assertRaises(ValueError):
                    runner.evaluation_checkpoint("R8A", source)


class Losses(unittest.TestCase):
    def test_a_keeps_all_seconds_in_denominator(self):
        y = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
        teacher = F.one_hot(y, 2).double().requires_grad_()
        student = torch.zeros_like(teacher, requires_grad=True)
        loss, stats = round8.foreground_distillation(teacher, student, y, 1, .75)
        self.assertAlmostEqual(loss.item(), .05 * .15 * 2 / 7)
        old = .05 * run_distillation_loss(teacher, student, y, same_run_mask(y), 1, .75)[0]
        self.assertAlmostEqual((loss + stats["pause_r7_term"] + stats["pure_r7_term"]).item(), old.item())
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(student.grad[y == 1].eq(0).all())
        self.assertGreater(student.grad[y == 0].norm().item(), 0)

    def test_b_uses_strict_winners_and_weights_all_background(self):
        # Background at column 1. First foreground loses only to BG. Exclude tie and wrong class.
        y = torch.tensor([[0, 0, 2, 1], [1, 1, 1, 1]])
        z = torch.tensor([[[.5, .6, .2], [.6, .4, .6], [.8, .2, .5], [.5, .3, .1]],
                          [[.1, .6, .3]]*4], dtype=torch.double, requires_grad=True)
        term, stats = round8.pair_ranking(z, y, 1, .75)
        self.assertEqual((stats["positive"], stats["pairs"]), (1, 5))
        expected = .10 * .05 * (np.logaddexp(0., 8.) + 3*np.logaddexp(0., -2.)) / 4
        self.assertAlmostEqual(term.item(), expected)
        changed = z.detach().clone()
        changed[..., 1] += .2
        torch.testing.assert_close(term, round8.pair_ranking(changed, y, 1, .75)[0])
        term.backward()
        self.assertTrue(z.grad[0, 1:3].eq(0).all())
        self.assertLess(z.grad[0, 0, 0], 0)
        self.assertGreater(z.grad[0, 0, 1], 0)
        self.assertLess(z.grad[1, 0, 1], 0)

    def test_b_empty_and_only_one_negative(self):
        for labels in ([[0, 0]], [[1, 1]]):
            z = torch.rand(1, 2, 3, requires_grad=True)
            term, _ = round8.pair_ranking(z, torch.tensor(labels), 1, .75)
            self.assertEqual(term.item(), 0.)
            term.backward()
            self.assertTrue(z.grad.eq(0).all())
        z = torch.tensor([[[.6, .5, .2]], [[.5, .5, .1]]])
        term, _ = round8.pair_ranking(z, torch.tensor([[0],[1]]), 1, .75)
        self.assertAlmostEqual(term.item(), .005*np.log(2))

    def test_c_negative_videos_shared_by_modalities(self):
        prompts = torch.tensor([[[1.,0.],[1.,0.]], [[0.,1.],[0.,1.]]], requires_grad=True)
        y = torch.tensor([[0,0],[1,1],[1,1],[1,1],[0,1]])
        # Candidate means .5, .8, .3. The shared winners are 2 and 1.
        def feat(x):
            t = torch.tensor(x)
            return torch.stack([t, (1-t*t).sqrt()], -1)[:,None].requires_grad_()
        v, a = feat([0.,1.,.8,-.4,1.]), feat([0.,0.,.8,1.,1.])
        term, info = round8.prompt_contrast(prompts, v, a, y, 1)
        self.assertAlmostEqual(term.item(), .1071*.25*(.2+.9+.2+.4))
        self.assertEqual(info['k'], 2)
        term.backward()
        self.assertIsNone(v.grad)
        self.assertIsNone(a.grad)
        self.assertGreater(prompts.grad[0].norm(), 0)
        self.assertTrue(prompts.grad[1].eq(0).all())
        for n in (1, 2):
            term, info = round8.prompt_contrast(prompts, v[:n], a[:n], y[:n], 1)
            self.assertEqual(info["k"], n-1)
            if n == 1:
                self.assertEqual(term.item(), 0.)
            term.backward()

    def test_d_agreement_disagreement_and_exceptions(self):
        z = torch.tensor([[[.97, 1., .7, .5]]*5], requires_grad=True)
        with torch.no_grad():
            z[0,3,2] = .97
        audio = torch.tensor([[[1., .8, .84, 0.]]*5], requires_grad=True)
        vision = torch.tensor([[[1., .6, .88, 0.], [.88,.6,1.,0.], [0.,.6,0.,0.],
                                [1.,.6,.88,0.], [1.,.6,0.,0.]]], requires_grad=True)
        valid = torch.tensor([[[1.],[1.],[1.],[1.],[0.]]])
        aux = {}
        out = round8.agreement_scores(z, audio, vision, valid, 1, enabled=True, evidence=aux)
        torch.testing.assert_close(out[...,1], torch.tensor([[.94,1.06,1.,1.,1.]]))
        torch.testing.assert_close(out[...,[0,2,3]], z[...,[0,2,3]])
        self.assertEqual(aux["vision_fg_ids"][0,1,0], 2)
        self.assertEqual(aux["pre_bg_pred"][0,0], 1)
        self.assertEqual(out.argmax(-1)[0,0], 0)
        out.sum().backward()
        torch.testing.assert_close(z.grad, torch.ones_like(z))
        self.assertIsNone(audio.grad)
        self.assertIsNone(vision.grad)
        self.assertIs(round8.agreement_scores(z,audio,vision,valid,1,enabled=False), z)
        more = round8.agreement_scores(z,audio,vision,torch.ones(1,1,1),1,enabled=True)
        self.assertLess(more[0,4,1], 1)

    def test_e_only_discount_easy_background_gradient(self):
        y = torch.tensor([[0, 1, 1], [1, 1, 1]])
        s = torch.tensor([[[0.,.8],[.4,.5],[.8,.2]], [[.3,1.]]*3],
                         dtype=torch.double, requires_grad=True)
        normal = scaled_event_cross_entropy(s,y,1,scale=4,pure_bg_weight=.75)
        term, _ = round8.easy_background_ce(s,y,1,4,.75)
        grad0, = torch.autograd.grad(normal,s)
        grad1, = torch.autograd.grad(term,s)
        ratio = s.new_tensor([[1.,.625,1.],[.25]*3])
        torch.testing.assert_close(grad1, grad0*ratio.unsqueeze(-1))

    def test_offline_auc_ties(self):
        t = np.array([[0,1,1,0]])
        x = np.array([[.1,.1,-.1,-.1]])
        zeros = np.zeros_like(t)
        ids = zeros[...,None]
        evidence = dict(true_score=x+1, best_other_fg_score=zeros, fg_gap=x,
                        av_valid=zeros, audio_fg_ids=ids, vision_fg_ids=ids, bg_delta=zeros)
        row = competition_diagnostics(np.array([[0,0,1,1]]),t,1,evidence)
        self.assertEqual(row["only_bg_seconds"],1)
        self.assertEqual(row["gap_auc_pct"],50)
        self.assertEqual(row["hit_at_4708_fp_pct"],"")
