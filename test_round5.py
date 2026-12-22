"""CPU tests for the four independent training-only variants on top of AT."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from abcd import center_features, masked_teacher, prompt_diversity, superclass_members
import run_experiments as runner
from utils.epoch_report import diagnostics


GROUPS = {"ATDIV": "--exp_encoded_div", "ATFG": "--exp_fg_clusters",
          "ATCL": "--exp_student_cl", "ATMASK": "--exp_teacher_mask"}


class FifthRound(unittest.TestCase):
    def test_only_one_change_from_at(self):
        with patch.object(sys, "argv", ["runner", *GROUPS]):
            opts = runner.parse_args()
        self.assertEqual(opts.groups, list(GROUPS))
        self.assertEqual((opts.seed, opts.epochs, opts.batch_size, opts.gpus), (54321, 5, 32, 1))
        target = Path("training results")
        at = runner.build_command("AT", target, opts)
        self.assertEqual([f for f in at if f.startswith("--exp_")], ["--exp_a", "--exp_t"])
        for group, flag in GROUPS.items():
            with patch.object(sys, "argv", ["runner", group.lower()]):
                one = runner.parse_args()
            self.assertEqual(one.groups, [group])
            self.assertEqual(runner.build_command(group, target, one), at + [flag])

    def test_fifth_round_explicit_shell_queue_is_serial(self):
        with tempfile.TemporaryDirectory(prefix="skel five ") as tmp:
            root = Path(tmp)
            for file in ("run_abcd.sh", "run_experiments.py"):
                shutil.copyfile(runner.ROOT / file, root / file)
            for split in ("train", "test"):
                for stream in ("audio", "video"):
                    (root / split / stream).mkdir(parents=True)
            (root / "weights").write_bytes(b"test")
            (root / "torch.py").write_text("""
class cuda:
    is_available = staticmethod(lambda: True)
    device_count = staticmethod(lambda: 1)
    get_device_name = staticmethod(lambda idx: 'cpu fake')
def empty(n, device):
    assert device == 'cuda:0'
""")
            (root / "train.py").write_text("""
import os, time, sys
from pathlib import Path
if '--help' in sys.argv:
    sys.exit(0)
assert os.environ['CUDA_VISIBLE_DEVICES'] == '3'
result = Path(sys.argv[sys.argv.index('--result_file') + 1])
with open('busy', 'x'):
    time.sleep(.03)
    result.write_text('{"best_metric": 0.50}')
Path('busy').unlink()
""")
            env = dict(os.environ, PYTHON=sys.executable, SKEL_DATA_DIR=tmp,
                       SKEL_IMAGEBIND=str(root / "weights"), CUDA_VISIBLE_DEVICES="3,5")
            proc = subprocess.run(["bash", "run_abcd.sh", *GROUPS], cwd=tmp, env=env,
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            folder, = (root / "ExpResults").glob("ABCD_*")
            plan = json.loads((folder / "plan.json").read_text())
            with (folder / "summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["experiment"] for r in rows], list(GROUPS))
            for r in rows:
                self.assertEqual((r["status"], r["gpu"]), ("done", "3"))
                cmd = plan["commands"][r["experiment"]]
                self.assertEqual([s for s in cmd if s.startswith("--exp_")],
                                 ["--exp_a", "--exp_t", GROUPS[r["experiment"]]])

    def test_diversity_matches_off_diagonal_cosine_squared(self):
        torch.manual_seed(13)
        encoded = torch.randn(47, 81, 8, requires_grad=True)
        prompts = encoded[:, :4]
        expected = torch.stack([F.cosine_similarity(prompts[:, i], prompts[:, j]).square()
                                for i in range(4) for j in range(i)]).mean()
        loss = prompt_diversity(prompts)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue((encoded.grad[:, :4].norm(dim=-1) > 0).all())
        self.assertFalse(encoded.grad[:, 4:].any())

    def test_foreground_clusters_preserve_original_class_ids(self):
        # Background deliberately in the middle. Its location must not affect the fit.
        feats = torch.tensor([[1., 0.], [0., 1.], [99., 99.], [.99, .01], [.01, .99]])
        original = superclass_members(feats, 2)
        self.assertEqual(sorted(np.concatenate(list(original.values()))), list(range(5)))
        for bg in (1000., -1000.):
            feats[2].fill_(bg)
            members = superclass_members(feats, 2, exclude_id=2)
            self.assertEqual({tuple(v) for v in members.values()}, {(0, 3), (1, 4)})

    def test_student_center_loss_has_foreground_gradients_in_both_branches(self):
        emb = {k: torch.randn(2, 10, 8, requires_grad=True)
               for k in ("vision_student", "audio_student")}
        emb.update(video_features_for_cl=torch.zeros(2, 10, 8),
                   audio_features_for_cl=torch.ones(2, 10, 8))
        base = center_features(emb)
        self.assertIs(base[0], emb["video_features_for_cl"])
        self.assertIs(base[1], emb["audio_features_for_cl"])
        for key, feat in zip(("vision_student", "audio_student"), center_features(emb, True)):
            torch.testing.assert_close(feat.norm(dim=-1), torch.ones(2, 10))
            (feat[:, :3] - 0.2).square().mean().backward()
            self.assertGreater(emb[key].grad[:, :3].norm().item(), 0)
            self.assertFalse(emb[key].grad[:, 3:].any())

    def test_teacher_mask_preserves_student_at_background_or_dropped_positions(self):
        student = torch.randn(3, 4, 8, requires_grad=True)
        update = torch.randn_like(student, requires_grad=True)
        valid = torch.tensor([[1, 0, 0, 1], [0, 0, 0, 0], [1, 1, 1, 1]])
        keep = torch.tensor([True, True, False])
        teacher = masked_teacher(student, student + update, valid, keep)
        active = torch.zeros_like(valid, dtype=torch.bool)
        active[0, [0, 3]] = True
        torch.testing.assert_close(teacher[active], (student + update)[active])
        torch.testing.assert_close(teacher[~active], student[~active])
        teacher.sum().backward()
        torch.testing.assert_close(update.grad, active[..., None].expand_as(student).float())
        torch.testing.assert_close(student.grad, torch.ones_like(student))

    def test_unseen_error_rates_use_correct_denominators(self):
        truth = np.array([[1, 1, 1, 9, 9], [9, 9, 9, 9, 9]])
        pred = np.array([[9, 1, 0, 1, 9], [9, 9, 9, 9, 9]])
        row = diagnostics(pred, truth, 9, np.array(["open", "close"]), np.ones(2), np.ones(2))
        self.assertEqual(row["unseen_fg_to_bg_pct"], 33.3333)
        self.assertEqual(row["unseen_fg_correct_pct"], 33.3333)
        self.assertEqual(row["unseen_bg_to_fg_pct"], 50.)
        self.assertEqual(row["seen_fg_correct_pct"], "")
        self.assertEqual(row["seen_bg_to_fg_pct"], 0.)


if __name__ == "__main__":
    unittest.main()
