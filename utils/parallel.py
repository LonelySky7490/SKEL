"""Single-node SKEL data parallelism. Batch sizes always refer to the full step."""
from datetime import timedelta
import os
import sys

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler


def initialize(expected=None, timeout_minutes=30):
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size not in (1, 2) or (expected is not None and size != expected):
        raise RuntimeError(f"Unexpected WORLD_SIZE={size}. Launch run_abcd.sh once, outside torchrun.")
    visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if visible < size:
        raise RuntimeError(f"Need {size} CUDA device(s), found {visible}. Check CUDA_VISIBLE_DEVICES.")
    local_rank = int(os.environ["LOCAL_RANK"]) if size > 1 else 0
    torch.cuda.set_device(local_rank)
    if size > 1:
        if not dist.is_available() or not dist.is_nccl_available():
            raise RuntimeError("Two GPUs require PyTorch with NCCL support.")
        dist.init_process_group("nccl", timeout=timedelta(minutes=timeout_minutes))
    return torch.device("cuda", local_rank)


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def make_loader(dataset, batch_size, *, training, seed, workers=8):
    size = world_size()
    sampler = None
    if size > 1:
        if batch_size % size:
            raise ValueError("Global batch size must be divisible by the number of GPUs")
        if training and len(dataset) % size:
            raise ValueError("Use one GPU for an odd-sized training split to avoid duplicate samples")
        sampler = DistributedSampler(dataset, shuffle=training, seed=seed)
    # NCCL processes must not fork loader workers after CUDA initialization.
    workers_per_rank = workers // size
    context = "spawn" if size > 1 and workers_per_rank else None
    return DataLoader(dataset, batch_size=batch_size // size, sampler=sampler,
                      shuffle=training and sampler is None, num_workers=workers_per_rank,
                      multiprocessing_context=context, pin_memory=True)


def denominator(count, *, eps=1e-8):
    """DDP averages gradients, so divide local sums by global_count / world_size."""
    if world_size() > 1:
        count = count.detach().clone()
        dist.all_reduce(count)
    total = count + eps if eps else count.clamp_min(1)
    return total / world_size() if world_size() > 1 else total


def gather_batch(tensor, remaining):
    """Undo DistributedSampler's striding and discard any padding on the last step."""
    parts = [torch.empty_like(tensor) for _ in range(world_size())]
    dist.all_gather(parts, tensor.contiguous())
    return torch.stack(parts, dim=1).flatten(0, 1)[:remaining]


def check_devices(expected):
    device = initialize(expected=expected, timeout_minutes=2)
    try:
        print(f"rank {rank()}: {device} ({torch.cuda.get_device_name(device)})", flush=True)
        if expected > 1:
            probe = torch.ones(1, device=device)
            dist.all_reduce(probe)
            if probe.item() != expected:
                raise RuntimeError("NCCL all-reduce returned the wrong sum")
            if rank() == 0:
                print("NCCL all-reduce OK")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    check_devices(int(sys.argv[1]))
