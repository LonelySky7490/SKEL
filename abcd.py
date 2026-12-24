"""Independent SKEL interventions without extra trainable weights."""

import torch
import torch.nn.functional as F


def prompt_diversity(tokens):
    """Eq. (5)-(6) on [classes, prompt positions, channels] only."""
    classes, count, _ = tokens.shape
    normalized = F.normalize(tokens, p=2, dim=-1)
    gram = torch.bmm(normalized, normalized.transpose(1, 2))
    eye = torch.eye(count, device=tokens.device).expand(classes, -1, -1)
    return ((gram - eye) ** 2).sum() / (classes * count * (count - 1))


def superclass_members(text_features, n_clusters, exclude_id=None):
    """Return original class IDs per cluster, even if one text was left out."""
    from sklearn.cluster import KMeans
    import numpy as np

    features = text_features.detach().cpu().numpy()
    class_ids = np.arange(len(features))
    if exclude_id is not None:
        class_ids = class_ids[class_ids != exclude_id]
        features = features[class_ids]
    kmeans = KMeans(n_clusters=min(n_clusters, len(features)), init="k-means++",
                    n_init=10, random_state=42)
    labels = kmeans.fit_predict(features)
    return {label: class_ids[labels == label] for label in np.unique(labels)}


def center_features(embeddings, student=False):
    """Choose the two representations aligned to projected centers in Eq. (12)."""
    if student:
        return (F.normalize(embeddings["vision_student"], dim=-1),
                F.normalize(embeddings["audio_student"], dim=-1))
    return embeddings["video_features_for_cl"], embeddings["audio_features_for_cl"]


def masked_teacher(student, teacher, valid_center, keep_sample):
    """Keep the Eq. (15) residual only at queries with a retained center."""
    active = valid_center.bool() & keep_sample[:, None]
    return torch.where(active.unsqueeze(-1), teacher, student)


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


def _second_weights(values, labels, bg_id, pure_bg_weight):
    """A pause inside an event video keeps full weight."""
    pure_bg = labels.eq(bg_id).all(dim=1, keepdim=True)
    return torch.ones_like(values).masked_fill(pure_bg, pure_bg_weight)


def scaled_event_cross_entropy(scores, labels, bg_id, *, scale=1.0, pure_bg_weight=1.0):
    """Training only. Scores are [B,T,C] after SKEL normalization, labels are [B,T]."""
    logits = scores.transpose(1, 2) * scale
    if pure_bg_weight == 1.0:
        return F.cross_entropy(logits, labels) / scale

    ce = F.cross_entropy(logits, labels, reduction="none")
    weights = _second_weights(ce, labels, bg_id, pure_bg_weight)
    return (weights * ce).sum() / (scale * weights.sum())


def same_run_mask(labels):
    """[B,T,T] membership in uninterrupted runs. Equal labels across a gap stay separate."""
    changes = labels[:, 1:].ne(labels[:, :-1])
    runs = F.pad(changes.long().cumsum(1), (1, 0))
    return runs[:, :, None].eq(runs[:, None, :])


def _true_margin(scores, labels):
    index = labels.unsqueeze(-1)
    true = scores.gather(-1, index).squeeze(-1)
    rival = scores.scatter(-1, index, -torch.inf).amax(dim=-1)
    return true - rival


def run_distillation_loss(teacher, student, labels, same_run, bg_id, pure_bg_weight,
                          *, foreground_only=False):
    """B/D. Use unscaled normalized scores. Return detached diagnostics alongside the loss."""
    with torch.no_grad():
        # Exclude the query before averaging, including in background runs.
        peers = same_run & ~torch.eye(labels.size(1), device=labels.device, dtype=torch.bool)
        margins = _true_margin(teacher, labels)
        other_sum = (peers * margins[:, None, :]).sum(-1)
        target = (other_sum / peers.sum(-1).clamp_min(1)).clamp(0., 0.15)
    student_margin = _true_margin(student, labels)
    deficits = F.relu(target - student_margin) * target.gt(0)
    if foreground_only:
        deficits = deficits.masked_fill(labels.eq(bg_id), 0)
    weights = _second_weights(deficits, labels, bg_id, pure_bg_weight)
    # Keep every second in the denominator, even if it provided no training signal.
    loss = (weights * deficits).sum() / weights.sum()
    return loss, target, student_margin.detach()


def run_attention_loss(logits, labels, same_run, bg_id):
    """C/D. KL(uniform in the run || attention) over valid queries, modalities and heads."""
    if not logits:
        raise ValueError("Run attention needs both temporal self-attention branches")
    # Each input is [B,H,T,T]. The query itself belongs to its target distribution.
    log_probs = F.log_softmax(torch.cat(logits, dim=1), dim=-1)
    length = same_run.sum(dim=-1)
    valid = labels.ne(bg_id) & length.ge(2)
    uniform = same_run.to(log_probs.dtype) / length.unsqueeze(-1)
    kl = F.kl_div(log_probs, uniform[:, None], reduction="none").sum(-1)
    loss = (kl.mean(dim=1) * valid).sum() / valid.sum().clamp_min(1)
    return loss, valid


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


def guard_background(scores, voted, bg_id):
    """Keep a background leader if neither immediate neighbor backs the bonus.

    Both the leader and neighbors come from the same pre-vote predictions,
    so a local correction cannot enable another correction farther away.
    """
    winner = scores.argmax(dim=-1)
    padded = F.pad(winner, (1, 1), value=-1)
    classes = torch.arange(scores.size(-1), device=scores.device)
    adjacent = ((padded[:, :-2, None] == classes) | (padded[:, 2:, None] == classes))
    keep_bonus = winner.ne(bg_id).unsqueeze(-1) | adjacent
    return torch.where(keep_bonus, voted, scores)


def boundary_margin(scores, labels, bg_id):
    """On a real onset/offset, rank event-vs-background evidence across the edge."""
    left, right = labels[:, :-1], labels[:, 1:]
    onset = left.eq(bg_id) & right.ne(bg_id)
    edge = left.eq(bg_id) ^ right.eq(bg_id)
    event = torch.where(onset, right, left).unsqueeze(-1)
    margin = scores - scores[..., bg_id:bg_id + 1]
    change = (margin[:, 1:] - margin[:, :-1]).gather(-1, event).squeeze(-1)
    oriented = torch.where(onset, change, -change)
    return (F.relu(0.10 - oriented) * edge).sum() / edge.sum().clamp_min(1)


def _path_messages(fg, bg):
    """Best prefix ending at each possible next state, excluding its emission."""
    # Parallel two-state chains, one per foreground candidate. No start penalty.
    to_bg = to_fg = torch.zeros_like(fg[:, 0])
    before_bg, before_fg = [to_bg], [to_fg]
    for t in range(fg.size(1) - 1):
        end_bg = to_bg + bg[:, t]
        end_fg = to_fg + fg[:, t]
        to_bg = torch.maximum(end_bg, end_fg - 0.06)
        to_fg = torch.maximum(end_fg, end_bg - 0.06)
        before_bg.append(to_bg)
        before_fg.append(to_fg)
    return torch.stack(before_bg, dim=1), torch.stack(before_fg, dim=1)


def path_support(scores, bg_id):
    """Bounded max-marginal correction for one foreground class with optional gaps."""
    if scores.size(1) <= 1 or scores.size(-1) <= 1:
        return scores
    bg = scores[..., bg_id:bg_id + 1]
    fg = torch.cat((scores[..., :bg_id], scores[..., bg_id + 1:]), dim=-1)
    left_bg, left_fg = _path_messages(fg, bg)
    right_bg, right_fg = _path_messages(fg.flip(1), bg.flip(1))
    # Even at a background second, both halves must use the SAME class.
    best_bg = (left_bg + right_bg.flip(1)).amax(dim=-1, keepdim=True)
    context = left_fg + right_fg.flip(1) - best_bg
    adjusted = fg + 0.5 * context.clamp(-0.12, 0.12)
    return torch.cat((adjusted[..., :bg_id], bg, adjusted[..., bg_id:]), dim=-1)


def vote_stages(scores, bg_id, *, local=False, path=False):
    """Return the final predictions and the two intermediate scores for auditing."""
    voted = peer_support(scores, bg_id)
    guarded = guard_background(scores, voted, bg_id) if local else voted
    final = path_support(guarded, bg_id) if path else guarded
    return final, voted, guarded
