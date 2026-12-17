"""Independent SKEL ablations. No trainable weights or mutable run state here."""

import torch
import torch.nn.functional as F
from utils.parallel import denominator


def project_prompts(tokens, count, projector, *, fix_axis=False, full_fg=False):
    """A changes the existing guide. C needs class-aligned prompts for its own loss."""
    # post_transformer_layer has already returned [classes, sequence, channels].
    aligned = None
    if fix_axis or full_fg:
        aligned = F.normalize(projector(tokens[:, :count, :]), dim=-1)
    if fix_axis:
        guide = aligned
    else:
        # Reproduce the original mixed-clip objective in BASE and single B/C/D.
        legacy = tokens[:count, :, :].permute(1, 0, 2)
        guide = F.normalize(projector(legacy), dim=-1)
    return guide, aligned if full_fg else None


def pool_text(tokens, attn_pool, eot_idx=None):
    """B masks only positions after EOT, before any prompt is prepended."""
    if eot_idx is None:
        weights = attn_pool(tokens)
    else:
        positions = torch.arange(tokens.size(0), device=tokens.device)[:, None]
        scores = attn_pool[0](tokens).squeeze(-1)
        scores = scores.masked_fill(positions > eot_idx[None, :], -torch.inf)
        weights = scores.softmax(dim=0).unsqueeze(-1)
    return (tokens * weights).sum(dim=0)


def full_foreground_pull(prompts, labels, fg_mask, bg_id, visual_avg, audio_avg):
    """C adds a pull term only for clips with no background. No negative pair."""
    keep = fg_mask.bool().all(dim=1) & labels.ne(bg_id)
    selected = prompts[labels]
    visual = F.cosine_similarity(selected[:, 0], visual_avg.detach(), dim=-1)
    audio = F.cosine_similarity(selected[:, 1], audio_avg.detach(), dim=-1)
    pull = (1 - visual) + (1 - audio)
    return (pull * keep).sum() / denominator(keep.sum(), eps=0)


def fuse_similarities(audio, vision, signed=False):
    """D uses the same rule in training and evaluation, before the original min-max."""
    if signed:
        return 0.5 * (audio + vision) - 0.25 * (audio - vision).abs()
    return torch.sqrt(F.relu(audio * vision))


def hard_two_cross_entropy(logits, labels):
    """H: reweight the two hardest seconds in all-foreground or all-background clips."""
    # logits [B,10,C], labels [B,10]. Rank by competitor margin, not by CE.
    ce = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    with torch.no_grad():
        target = labels.unsqueeze(-1)
        correct = logits.gather(-1, target).squeeze(-1)
        competitor = logits.scatter(-1, target, -torch.inf).amax(dim=-1)
        hardest = (competitor - correct).topk(2, dim=1).indices
        constant = (labels == labels[:, :1]).all(dim=1)
    ordinary = ce.mean(dim=1)
    hard = ce.gather(1, hardest).mean(dim=1)
    return torch.where(constant, 0.85 * ordinary + 0.15 * hard, ordinary).mean()
