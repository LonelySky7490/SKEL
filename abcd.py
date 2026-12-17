"""Independent SKEL interventions without extra trainable weights."""

import torch
import torch.nn.functional as F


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
    return (pull * keep).sum() / keep.sum().clamp_min(1)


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


def training_schedule(optimizer, early_decay=False):
    """ATLR takes its first smaller step at epoch 4 (scheduler steps at epoch end)."""
    milestones, gamma = ([3], 0.25) if early_decay else ([10, 20, 30], 0.75)
    return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)


def peer_support(scores, bg_id):
    """V: bounded foreground evidence from the OTHER seconds of the same video."""
    # scores: [B,T,C] after SKEL normalization. No class labels or batch peers.
    others = scores.size(1) - 1
    if others == 0:
        return scores
    with torch.no_grad():
        top = scores.topk(2, dim=-1)
        winner = top.indices[..., 0]
        eligible = winner.ne(bg_id) & (top.values[..., 0] > top.values[..., 1])
        votes = F.one_hot(winner, num_classes=scores.size(-1)) * eligible.unsqueeze(-1)
        majority = 2 * (votes.sum(dim=1, keepdim=True) - votes) > others
    # Only the discrete gate is detached. The classification loss also trains
    # the other seconds that support this decision. No recursive voting.
    probs = (scores / 0.10).softmax(dim=-1)
    support = (probs.sum(dim=1, keepdim=True) - probs) / others
    return scores + 0.15 * majority * support


def foreground_av_contrast(audio, vision, labels, categories, bg_id):
    """X: retrieve the matching student clip across modalities, in both directions."""
    # Only annotated foreground seconds contribute. A same-class clip is
    # ambiguous as a negative, and a pure-background clip has no positive.
    fg = labels.ne(bg_id)
    valid = fg.any(dim=1) & categories.ne(bg_id)
    negative = valid[:, None] & valid[None, :] & categories[:, None].ne(categories[None, :])
    eligible = negative.any(dim=1)
    index = torch.arange(labels.size(0), device=labels.device)
    allowed = negative | torch.eye(labels.size(0), device=labels.device, dtype=torch.bool)

    def pool(features):
        mean = (features * fg.unsqueeze(-1)).sum(dim=1) / fg.sum(dim=1, keepdim=True).clamp_min(1)
        return F.normalize(mean, dim=-1)

    similarities = pool(audio) @ pool(vision).T / 0.07
    # The diagonal stays finite even for rows without negatives. Those rows
    # receive zero weight so an all-background or one-class batch is safe.
    logits = similarities.masked_fill(~allowed, -torch.inf)
    a2v = F.cross_entropy(logits, index, reduction="none")
    v2a = F.cross_entropy(logits.T, index, reduction="none")
    return (0.5 * (a2v + v2a) * eligible).sum() / eligible.sum().clamp_min(1)
