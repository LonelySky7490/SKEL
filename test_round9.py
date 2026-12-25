"""CPU regression checks for the ten single-GPU round-nine runs."""
import contextlib
import csv
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import round9
import run_experiments as runner
from utils.epoch_report import round9_diagnostics


ORDER = "R9D R9A R9B R9C R9G R9H R9J R9E R9I R9F".split()


class Launch(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(set(ORDER), set(round9.GROUPS))
        for name in ORDER:
            self.assertEqual(round9.training_terms(name, 1), ())
            for epoch in (2, 3, 4, 5):
                expected = {"R9D": (), "R9B": ("R9B",) if epoch < 4 else (),
                            "R9C": ("R9A", "R9B") if epoch < 4 else ("R9A",)}
                self.assertEqual(round9.training_terms(name, epoch), expected.get(name, (name,)))

    def test_default_queue_serial_single_and_retest(self):
        with tempfile.TemporaryDirectory(prefix="round nine ") as tmp:
            path = Path(tmp).resolve()
            (path / "train.py").write_text("""
import os, sys, time
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES'] == '5'
group = sys.argv[sys.argv.index('--round9')+1]
out = Path(sys.argv[sys.argv.index('--result_file')+1])
assert out.parent.name == group
with open("busy","x"):
    time.sleep(.05)
    out.write_text('{"best_metric": 0.60}')
    ckpt = out.parent / ('model_' + group + '_epoch04.pth.tar')
    ckpt.touch()
    print("Evaluation results (acc): 0.7000 (Segment-level F1score): 0.6000 (Event-level F1score): 0.5000")
    print("best average result at epoch-3: 0.6")
    print("best model is saved to ",ckpt)
Path("busy").unlink()
""")
            with patch.object(runner, "ROOT", path), patch.object(runner, "check_environment"), \
                    patch.dict(os.environ, CUDA_VISIBLE_DEVICES="5,7"), \
                    patch.object(sys, "argv", ["runner", "--output", tmp]), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(), 0)
            folder, = path.glob("ABCD_*")
            plan = json.loads((folder / "plan.json").read_text())
            self.assertEqual(list(plan["commands"]), ORDER)
            self.assertEqual(plan["gpu_by_experiment"], dict.fromkeys(ORDER, "5"))
            with (folder / "summary.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["experiment"] for row in rows if row["status"] == "done"], ORDER)
            self.assertTrue(all(row["best_epoch"] == "4" for row in rows))
            for name in ORDER:
                with patch.object(sys, "argv", ["runner", name.lower()]):
                    args = runner.parse_args()
                self.assertEqual((args.groups, args.seed, args.epochs, args.batch_size, args.gpus),
                                 ([name], 54321, 5, 32, 1))
                base = runner.build_command("AT-S4-BG", folder / name, args)
                self.assertEqual(plan["commands"][name], base + ["--round9", name])
                ckpt = folder / name / f"model_{name}_epoch04.pth.tar"
                for source in (folder, ckpt):
                    with patch.object(sys, "argv", ["runner", name, "--evaluate", str(source)]):
                        test = runner.build_command(name, path, runner.parse_args())
                    self.assertIn("--evaluate", test)
                    self.assertNotIn("--result_file", test)
                    self.assertEqual(test[test.index("--resume")+1], str(ckpt))
                    self.assertEqual(test[-2:], ["--round9", name])
                with self.assertRaises(ValueError):
                    runner.evaluation_checkpoint("R9B" if name == "R9A" else "R9A", ckpt)


class WeightAverage(unittest.TestCase):
    def test_raw_restore_and_saved_average(self):
        model = nn.Linear(2, 1)
        model.bias.requires_grad_(False)
        model.register_buffer("tag", torch.tensor(0))
        avg = round9.WeightAverage()
        for epoch, number in enumerate((80., 90., 2., 6., 10.), 1):
            with torch.no_grad():
                model.weight.fill_(number)
                model.bias.fill_(epoch)
                model.tag.fill_(epoch)
            avg.update(model, epoch)
            with avg.installed(model):
                self.assertTrue(model.weight.eq([80,90,2,4,6][epoch-1]).all())
                self.assertEqual(model.bias.item(), epoch)
                self.assertEqual(model.tag.item(), epoch)
                if epoch == 5:
                    saved = io.BytesIO()
                    torch.save(model.state_dict(), saved)
            self.assertTrue(model.weight.eq(number).all())
        self.assertEqual(list(avg.mean), ["weight"])
        saved.seek(0)
        self.assertTrue(torch.load(saved, weights_only=True)["weight"].eq(6).all())
        with self.assertRaises(RuntimeError), avg.installed(model):
            raise RuntimeError("interrupted validation")
        self.assertTrue(model.weight.eq(10).all())

    def test_raw_evaluation_does_not_advance_rng(self):
        generator = torch.Generator().manual_seed(123)
        loader = DataLoader(torch.arange(12), shuffle=True, generator=generator)

        def sample():
            return (random.random(), np.random.rand(), torch.rand(1).item(),
                    torch.cat(list(loader)).tolist())

        with round9.isolated_evaluation(loader, torch.device("cpu")):
            first = sample()
        self.assertEqual(sample(), first)


class StudentTerms(unittest.TestCase):
    def test_coverage_full_mixed_and_pure(self):
        y = torch.tensor([[0,0],[0,2],[2,2]])
        z = torch.full((3,2,3), .5, dtype=torch.double, requires_grad=True)
        loss, _ = round9.coverage_loss(z, y, 2, .75)
        # Full/empty each have just one annotated state. Mixed averages two.
        self.assertAlmostEqual(loss.item(), .03 * (1/3 + .5 + .75/3) / 2.75)
        loss.backward()
        self.assertTrue((z.grad[...,2][y==2] < 0).all())
        self.assertTrue((z.grad[...,2][y==0] > 0).all())
        self.assertTrue((z.grad[...,1][y==0] == 0).all())
        self.assertTrue((z.grad[...,0][y==0] < 0).all())

    def test_three_rivals_only_on_active_seconds(self):
        z = torch.tensor([[[.3,.7,.4,.5,.8,.6],[.3,.6,.4,.5,.8,.6],[.9,.1,.9,.2,.1,.1]],
                          [[.5]*6]*3], requires_grad=True)
        y = torch.tensor([[0,0,4],[4,4,4]])
        loss, stats = round9.rival_loss(z,y,torch.tensor([0,4]),4)
        self.assertEqual(stats["videos"], 1)
        self.assertAlmostEqual(loss.item(), .005 * math.log(1+math.exp(3.5)+math.exp(3)+math.exp(2)))
        loss.backward()
        self.assertTrue(z.grad[0,:2,0].lt(0).all())
        self.assertTrue(z.grad[0,:2,[1,3,5]].gt(0).all())
        self.assertTrue(z.grad[..., [2,4]].eq(0).all())
        self.assertTrue(z.grad[y==4].eq(0).all())
        empty, _ = round9.rival_loss(z,y.fill_(4),torch.tensor([4,4]),4)
        self.assertEqual(empty.item(), 0.)
        empty.backward()

    def test_opposite_modality_selects_negative(self):
        # Vision prefers pause 1, audio prefers pause 2. Never mine true events.
        v = torch.tensor([[[1.,0.],[.8,.2],[.2,.8]],[[1.,0.],[0.,1.],[0.,1.]]],requires_grad=True)
        a = torch.tensor([[[1.,0.],[.2,.8],[.8,.2]],[[1.,0.],[1.,0.],[0.,1.]]],requires_grad=True)
        y = torch.tensor([[0,1,1],[0,0,1]])
        mean = torch.tensor([[.5,.5],[0.,1.]])
        out_v, out_a, mask = round9.cross_modal_negatives(v,a,torch.eye(2),y,y[:,0],1,mean,mean)
        self.assertEqual(mask.tolist(), [True,False])
        for output in (out_v, out_a):
            torch.testing.assert_close(output, torch.tensor([[.35,.65],[0.,1.]]))
            self.assertFalse(output.requires_grad)

    def test_masked_recovery(self):
        class Temporal(nn.Module):
            def __init__(self):
                super().__init__()
                self.gain = nn.Parameter(torch.tensor(.8))

            def forward(self, a, v):
                self.mask = torch.stack((a == 0, v == 0)).all(-1)
                torch.rand(5)
                return self.gain * (a + a.mean(1,keepdim=True)), self.gain * (v + v.mean(1,keepdim=True))

        layer = Temporal()
        a = torch.ones(3, 5, 4, requires_grad=True)
        v = torch.ones_like(a, requires_grad=True)
        features = dict(temporal_inputs=(a,v), audio=a, vision=v, audio_student=a)
        labels = torch.tensor([[1,0,0,0,1],[1,1,1,1,1],[1,0,1,0,1]])
        before = torch.get_rng_state()
        loss, pred, stats = round9.masked_recovery(layer,features,labels,1,.75,123)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(stats["eligible"], 2)
        self.assertEqual(layer.mask.sum().item(), 2)
        self.assertEqual(layer.mask[:,0,2].sum().item(), 1)
        self.assertEqual(layer.mask[:,1,1:-1].sum().item(), 1)
        self.assertTrue(a.eq(1).all() and v.eq(1).all())
        self.assertAlmostEqual(loss.item(), .005*(1-.8*.8)**2)
        loss.backward()
        self.assertIsNone(a.grad)
        self.assertIsNone(v.grad)
        self.assertLess(layer.gain.grad.item(),0)
        empty, source, _ = round9.masked_recovery(layer,features,labels[2:],1,.75,123)
        self.assertEqual(empty.item(),0.)
        self.assertEqual(torch.autograd.grad(empty,source)[0].abs().sum().item(),0.)

    def test_error_breakdown(self):
        truth = np.array([[1,1,1,1,1],[2,2,3,2,2],[1,1,1,1,1]])
        pred = np.array([[1,3,1,2,1],[2,2,2,2,2],[2,2,2,2,2]])
        extra = {"true_score": np.ones_like(truth), "best_other_fg_score": np.zeros_like(truth)}
        row = round9_diagnostics(pred,truth,3,np.array(["open","close","open"]),extra, [2])
        absent = round9_diagnostics(pred[:1], truth[:1], 3, np.array(["open"]), {k: v[:1] for k, v in extra.items()}, [2])
        self.assertEqual(absent["unseen_to_seen_seconds"], 1)
        self.assertEqual(row,dict(unseen_full_topfg_missed=1, fg_holes_to_bg=1,
                                  fg_holes_to_wrong=1, pause_to_event=1, wrong_fg_seconds=6,
                                  repeated_wrong_fg_seconds=5, constant_wrong_fg_videos=1,
                                  unseen_to_seen_seconds=6))

class TargetTerm(unittest.TestCase):
    def test_gradient_on_event_pause_and_pure(self):
        # BG is column 1. On the pure clip class 2 wins the clip mean,
        # despite losing the first second. The source category is not used.
        s = torch.tensor([[[.6, .5, .8], [.4, .6, .9]], [[.8, .4, .7], [.1, .2, .7]]],
                         dtype=torch.double, requires_grad=True)
        t = s.detach().clone().requires_grad_()
        y = torch.tensor([[0, 1], [1, 1]])
        cat = torch.tensor([0, 1])
        loss, stats = round9.target_term(s, t, y, cat, 1, .75, gated=False)
        want = sum(w * math.log1p(math.exp(x)) for w, x in
                   [(1, -1), (1, -2), (.75, 3), (.75, 5)]) * .10 * .05 / 3.5
        self.assertAlmostEqual(loss.item(), want)
        self.assertEqual(int(stats["used"]), 4)
        loss.backward()
        self.assertIsNone(t.grad)
        self.assertEqual(s.grad.sign().tolist(),
                         [[[-1, 1, 0], [1, -1, 0]], [[0, -1, 1], [0, -1, 1]]])

    def test_teacher_must_be_right_and_stronger(self):
        # Foreground throughout. Teacher is wrong, weaker, tied, then useful.
        s = torch.tensor([[[.1,.5], [.9,.1], [.6,.3], [.1,.5]]], requires_grad=True)
        t = torch.tensor([[[.4,.5], [.6,.1], [.6,.3], [.6,.4]]], requires_grad=True)
        loss, stats = round9.target_term(s, t, torch.zeros(1,4,dtype=torch.long),
                                  torch.tensor([0]), 1, .75, gated=True)
        loss.backward()
        self.assertIsNone(t.grad)
        self.assertEqual(stats["used"].item(), 1)
        self.assertAlmostEqual(loss.item(), .005 * math.log1p(math.exp(4)) / 4)
        self.assertTrue((s.grad[0,:3] == 0).all())
        self.assertLess(s.grad[0,3,0].item(), 0)

    def test_no_supported_seconds_and_singleton_batch(self):
        s = torch.ones(1,10,47, requires_grad=True)
        t = s.detach().clone().requires_grad_()
        loss, stats = round9.target_term(s, t, torch.full((1,10),46), torch.tensor([46]),
                                  46, .75, gated=True)
        loss.backward()
        self.assertEqual(stats["used"].item(), 0)
        self.assertEqual(loss.item(), 0.)
        self.assertTrue(s.grad.eq(0).all())
        self.assertIsNone(t.grad)

    def test_real_score_shapes_and_optimizer(self):
        y = torch.tensor([[0]*10, [46,2]*5, [46]*10])
        cat = torch.tensor([0,2,46])
        s = torch.full((3,10,47), .5, requires_grad=True)
        t = torch.nn.functional.one_hot(y, 47).float().requires_grad_()
        for gated in (True, False):
            loss, stats = round9.target_term(s, t, y, cat, 46, .75, gated=gated)
            self.assertEqual(stats['used'].item(), 30)
            self.assertEqual(stats['pause_supported'].item(), 5)
            self.assertAlmostEqual(loss.item(), .005 * math.log(2))
        opt = torch.optim.SGD([s], lr=1.)
        loss.backward()
        opt.step()
        self.assertIsNone(t.grad)
        self.assertLess(round9.target_term(s, t, y, cat, 46, .75, gated=False)[0].item(), loss.item())


if __name__ == "__main__":
    unittest.main()
