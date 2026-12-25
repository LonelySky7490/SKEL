"""Training and weight averaging for SKEL round nine.

G-J adapt ideas from Jeong & Kim, RIVEL (arXiv:2612.24100) to the existing
student and prompt features. No retrieval or logit adjustment at inference.
"""
from contextlib import contextmanager
import random

import numpy as np
import torch
import torch.nn.functional as F

from abcd import _second_weights


GROUPS = tuple("R9" + c for c in "ABCDEFGHIJ")
STUDENT_TERMS = ("R9E", "R9G", "R9H", "R9J")


def training_terms(group, epoch):
    """One-based epochs. D always trains the unchanged baseline."""
    if not group or epoch < 2 or group == "R9D":
        return ()
    if group in ("R9A", "R9B", "R9C"):
        a = ("R9A",) if group != "R9B" else ()
        b = ("R9B",) if group != "R9A" and epoch <= 3 else ()
        return a + b
    return (group,)


class WeightAverage:
    """D. Keep a running FP32 average of trainable parameters only, on CPU."""
    def __init__(self):
        self.count = 0
        self.mean = {}

    @torch.no_grad()
    def update(self, model, epoch):
        if epoch < 3:
            return
        self.count += 1
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                value = parameter.detach().to(device="cpu", dtype=torch.float32)
                if self.count == 1:
                    self.mean[name] = value.clone()
                else:
                    self.mean[name].lerp_(value, 1. / self.count)

    @contextmanager
    def installed(self, model):
        """Keep the parameters installed through validation AND checkpoint save."""
        if self.count < 2:
            yield
            return
        original = {}
        params = dict(model.named_parameters())
        try:
            with torch.no_grad():
                for name, value in self.mean.items():
                    original[name] = params[name].detach().to(device="cpu", copy=True)
                    params[name].copy_(value)
            yield
        finally:
            with torch.no_grad():
                for name, value in original.items():
                    params[name].copy_(value)


@contextmanager
def isolated_evaluation(loader, device):
    """D. The extra raw evaluation must not advance the next training epoch."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    generators = {g: g.get_state() for g in (getattr(loader, "generator", None),
                                             getattr(loader.sampler, "generator", None)) if g is not None}
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        for generator, state in generators.items():
            generator.set_state(state)


def coverage_loss(student, labels, bg, pure_weight):
    """E. Soft overlap per video over its annotated states only."""
    fg = labels.ne(bg)
    positive = student.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    negative = torch.cat((student[..., :bg], student[..., bg + 1:]), -1).amax(-1)
    margin = torch.where(fg, positive, negative) - student[..., bg]
    p = torch.sigmoid(margin / .10)

    def distance(q, mask):
        return 1. - (2 * (q * mask).sum(1) + 1e-6) / (q.sum(1) + mask.sum(1) + 1e-6)

    has_fg, has_bg = fg.any(1), (~fg).any(1)
    states = has_fg.to(p.dtype) + has_bg.to(p.dtype)
    per_video = (has_fg * distance(p, fg) + has_bg * distance(1 - p, ~fg)) / states
    weights = _second_weights(p, labels, bg, pure_weight)[:, 0]
    return .03 * (per_video * weights).sum() / weights.sum(), {
        "videos": labels.size(0), "full": (~has_bg).sum(), "pure": (~has_fg).sum(),
        "mixed": (has_fg & has_bg).sum(), "weak_fg": (fg & margin.detach().lt(0)).sum(),
    }


def masked_recovery(layer, embeddings, labels, bg, pure_weight, seed):
    """F. Mask one interior token in one stream, with no second backbone pass."""
    audio, vision = embeddings["temporal_inputs"]
    device = audio.device
    inside = (labels[:, 1:-1] == labels[:, :-2]) & (labels[:, 1:-1] == labels[:, 2:])
    rows = inside.any(1).nonzero(as_tuple=True)[0]
    if not rows.numel():
        # Keep a graph-connected zero for backward and sampled gradient logs.
        source = embeddings["audio_student"]
        return source.sum() * 0., source, {"eligible": 0}

    # Draw separately from the main RNG. Isolate the extra temporal dropout too.
    gen = torch.Generator(device=device).manual_seed(seed)
    t = torch.multinomial(inside[rows].float(), 1, generator=gen).squeeze(1) + 1
    use_audio = torch.rand(rows.numel(), generator=gen, device=device) < .5
    a, v = audio.detach().index_select(0, rows), vision.detach().index_select(0, rows)
    a[use_audio, t[use_audio]] = 0.
    v[~use_audio, t[~use_audio]] = 0.
    with torch.random.fork_rng(devices=[device] if audio.is_cuda else []):
        out_a, out_v = layer(a, v)
    ix = torch.arange(rows.numel(), device=device)
    restored = torch.where(use_audio[:, None], out_a[ix, t], out_v[ix, t])
    target = torch.where(use_audio[:, None], embeddings["audio"].detach()[rows, t],
                         embeddings["vision"].detach()[rows, t])
    weights = _second_weights(audio[..., 0], labels, bg, pure_weight)[rows, t]
    error = (restored - target).square().mean(-1)
    loss = .005 * (error * weights).sum() / weights.sum()
    return loss, restored, {"eligible": rows.numel(), "audio": use_audio.sum(),
                            "vision": (~use_audio).sum(), "fg": labels[rows, t].ne(bg).sum()}


@torch.no_grad()
def cross_modal_negatives(vision, audio, text, labels, categories, bg, v_mean, a_mean):
    """I. Each modality picks the other modality's difficult pause, within a clip."""
    negative = labels.eq(bg)
    count = negative.sum(1)
    eligible = (count >= 2) & (count < labels.size(1)) & categories.ne(bg)
    rows = torch.arange(labels.size(0), device=labels.device)

    def choose(features):
        event = F.cosine_similarity(features, text[categories, None], dim=-1)
        background = F.cosine_similarity(features, text[bg], dim=-1)
        return (event - background).masked_fill(~negative, -torch.inf).argmax(1)

    v_index, a_index = choose(audio), choose(vision)
    v = torch.where(eligible[:, None], .5 * (v_mean + vision[rows, v_index]), v_mean)
    a = torch.where(eligible[:, None], .5 * (a_mean + audio[rows, a_index]), a_mean)
    return v, a, eligible


def rival_loss(student, labels, categories, bg):
    """J. Four-way classification among the true event and three persistent rivals."""
    active = labels.ne(bg)
    usable = active.any(1)
    if not usable.any():
        return student.sum() * 0., {"videos": 0}
    pooled = (student * active.unsqueeze(-1)).sum(1) / active.sum(1, keepdim=True).clamp_min(1)
    pooled = pooled[usable]
    targets = categories[usable, None]
    with torch.no_grad():
        candidates = pooled.detach().scatter(1, targets, -torch.inf)
        candidates[:, bg] = -torch.inf
        rivals = candidates.topk(3, dim=1).indices
    scores = pooled.gather(1, torch.cat((targets, rivals), 1))
    loss = .05 * .10 * F.cross_entropy(scores / .10, torch.zeros_like(targets[:, 0]))
    return loss, {"videos": pooled.size(0), "lost_to_rival": (scores[:, 0] < scores[:, 1]).sum(),
                  "fg_seconds": active.sum()}


def target_term(student, teacher, labels, categories, bg, pure_weight, *, gated):
    """G/H. OV-AVEBench has at most one active non-background class per video.

    student and teacher are unscaled [B,T,C] scores. categories comes from the
    training loader and equals bg for pure clips. The same candidate is used for
    every second, including inactive intervals. Only student gets this gradient.
    """
    active = labels.ne(bg)
    pure = ~active.any(dim=1)
    with torch.no_grad():
        # Do not look up the source category of background-only videos.
        pooled = student.detach().mean(dim=1)
        pooled[:, bg] = -torch.inf
        candidate = torch.where(pure, pooled.argmax(dim=1), categories.reshape(-1))
        index = candidate[:, None, None].expand(-1, labels.shape[1], 1)
        sign = active.to(student.dtype) * 2 - 1

    def signed_margin(z):
        return sign * (z.gather(-1, index).squeeze(-1) - z[..., bg])

    margin = signed_margin(student)
    with torch.no_grad():
        t = signed_margin(teacher)
        supported = (t > 0) & (t > margin.detach())
        keep = supported if gated else torch.ones_like(active)
        weight = _second_weights(margin, labels, bg, pure_weight)

    temperature = 0.10
    per_second = temperature * F.softplus(-margin / temperature)
    # Keep a fixed denominator so that a sparse gate cannot amplify a few points.
    loss = 0.05 * (per_second * weight * keep).sum() / weight.sum()
    with torch.no_grad():
        stats = {"used": keep.sum(), "seconds": active.numel()}
        for name, mask in (("fg", active), ("pause", ~active & ~pure[:, None]),
                           ("pure", pure[:, None].expand_as(active))):
            stats[name + "_n"] = mask.sum()
            stats[name + "_supported"] = (mask & supported).sum()
            stats[name + "_teacher_ok"] = (mask & (t > 0)).sum()
            stats[name + "_student_ok"] = (mask & (margin > 0)).sum()
    return loss, stats
