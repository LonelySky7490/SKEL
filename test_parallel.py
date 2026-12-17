"""CPU-only regression checks for the launcher, sampler, metrics and DDP gradients."""
import contextlib
from datetime import timedelta
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import run_experiments as runner
from utils import parallel


def _check_two_ranks(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank,
                            timeout=timedelta(seconds=45))
    try:
        # Check all training rows including the short last step, and shuffle by epoch.
        train = parallel.make_loader(range(13182), 32, training=True, seed=54321, workers=0)
        assert train.batch_size == 16 and len(train) == 412
        indices = torch.tensor(list(train.sampler))
        complete = parallel.gather_batch(indices, 13182)
        torch.testing.assert_close(complete.sort().values, torch.arange(13182))
        train.sampler.set_epoch(1)
        assert list(train.sampler) != indices.tolist()

        # Shuffle is off for evaluation. An odd tail must not repeat the first video.
        test = parallel.make_loader(range(9), 4, training=False, seed=54321, workers=0)
        batches = [parallel.gather_batch(rows, 9 - 4 * i).tolist() for i, rows in enumerate(test)]
        assert batches == [[0, 1, 2, 3], [4, 5, 6, 7], [8]]

        model = DistributedDataParallel(nn.Linear(1, 1, bias=False))
        x = torch.arange(1., 7.).view(-1, 1)
        for valid in ([1, 0, 1, 0, 1, 0], [1, 1, 0, 1, 0, 1], [0] * 6):
            mask = torch.tensor(valid, dtype=torch.float32).view(-1, 1)
            local = mask[rank::2]
            model.zero_grad(set_to_none=True)
            total = (model(x[rank::2]) * local).sum()
            loss = total / parallel.denominator(local.sum())
            loss.backward()
            expected = (x * mask).sum() / (mask.sum() + 1e-8)
            torch.testing.assert_close(model.module.weight.grad.squeeze(), expected)
        # C uses an integer count with a floor of one. Only one rank has positives.
        count = torch.tensor(3 if rank == 0 else 0)
        assert parallel.denominator(count, eps=0).item() == 1.5
    finally:
        dist.destroy_process_group()


class ParallelTraining(unittest.TestCase):
    def test_launcher_preserves_all_training_arguments(self):
        with patch.object(sys, "argv", ["runner"]):
            single = runner.parse_args()
        with patch.object(sys, "argv", ["runner", "--gpus", "2"]):
            dual = runner.parse_args()
        self.assertEqual(single.gpus, 1)
        self.assertEqual(dual.groups, ["AT", "AH", "ATH", "AC"])
        for name in dual.groups:
            one = runner.build_command(name, Path("my run"), single)
            two = runner.build_command(name, Path("my run"), dual)
            self.assertEqual(one[:3], [sys.executable, "-u", "train.py"])
            self.assertEqual(two[:5], [sys.executable, "-u", "-m", "torch.distributed.run",
                                       "--nproc_per_node=2"])
            self.assertIn("--rdzv-endpoint=127.0.0.1:0", two)
            self.assertIn("--local-addr=127.0.0.1", two)
            self.assertEqual(two[two.index("train.py"):], one[2:])

    def test_bad_gpu_or_batch_count(self):
        for flags in (["--gpus", "3"], ["--gpus", "2", "--batch-size", "31"]):
            with patch.object(sys, "argv", ["runner"] + flags), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    runner.parse_args()

    def test_missing_gpu_is_detected_before_startup(self):
        with patch.dict("os.environ", {"WORLD_SIZE": "2", "LOCAL_RANK": "0"}), \
                patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=1):
            with self.assertRaisesRegex(RuntimeError, "Need 2 CUDA"):
                parallel.initialize(expected=2)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo unavailable")
    def test_two_process_batches_and_gradients(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = (Path(tmp).resolve() / "store").as_uri()
            torch.multiprocessing.spawn(_check_two_ranks, args=(path,), nprocs=2)


if __name__ == "__main__":
    unittest.main()
