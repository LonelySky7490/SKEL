"""Round eight. All epoch numbers passed to these helpers are one-based."""
import torch
import torch.nn.functional as F

from abcd import _second_weights, run_distillation_loss, same_run_mask


START = {"R8B": 2, "R8D": 2, "R8C": 2, "R8A": 2, "R8E": 4}


def active(group, epoch):
    return group if group and epoch >= START[group] else None


def _foreground(scores, bg):
    return torch.cat((scores[..., :bg], scores[..., bg + 1:]), dim=-1)


def regions(labels, bg):
    negative = labels.eq(bg)
    pure = negative.all(1, keepdim=True)
    return {"fg": ~negative, "pure": negative & pure, "pause": negative & ~pure}


def foreground_distillation(teacher, student, labels, bg, pure_weight):
    """A. Drop only the background numerator of R7B, retaining all seconds below."""
    kd, target, margin = run_distillation_loss(
        teacher, student, labels, same_run_mask(labels), bg, pure_weight, foreground_only=True)
    supported = target.gt(0)
    deficits = (target - margin).relu() * supported
    weights = _second_weights(margin, labels, bg, pure_weight)
    stats = {}
    for part, mask in regions(labels, bg).items():
        stats[part + "_support"] = (supported & mask).sum()
        stats[part + "_weak"] = ((deficits > 0) & mask).sum()
        stats[part + "_r7_term"] = .05 * (deficits * weights * mask).sum() / weights.sum()
    return .05 * kd, stats


def pair_ranking(student, labels, bg, pure_weight):
    """B. Eligible foreground vs every real background second in the training batch."""
    truth = student.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        rivals = student.detach().scatter(-1, labels.unsqueeze(-1), -torch.inf)
        rivals[..., bg] = -torch.inf
        positive = labels.ne(bg) & truth.gt(rivals.amax(-1))
    negative = labels.eq(bg)
    background = student[..., bg]
    pos = (truth - background)[positive]
    neg = (_foreground(student, bg).amax(-1) - background)[negative]
    weights = _second_weights(background, labels, bg, pure_weight)[negative]
    # Empty selections still produce a differentiable zero. A single 0.75
    # negative has total weight below 1, so don't clamp its denominator to 1.
    den = (pos.numel() * weights.sum()).clamp_min(1e-8)
    errors = .05 * F.softplus((.10 - pos[:, None] + neg[None, :]) / .05)
    by_negative = .10 * errors.sum(0) * weights / den
    pure = negative.all(1, keepdim=True).expand_as(labels)[negative]
    return by_negative.sum(), {
        "positive": pos.numel(), "fg": labels.ne(bg).sum(), "pairs": errors.numel(),
        "pure": pure.sum(), "pause": (~pure).sum(),
        "pure_term": by_negative.detach()[pure].sum(),
        "pause_term": by_negative.detach()[~pure].sum(),
    }


def prompt_contrast(prompts, vision, audio, labels, bg):
    """C. Visual/audio prompts share the same hard negative videos."""
    full = labels.ne(bg).all(1)
    pure = labels.eq(bg).all(1)
    if not full.any() or not pure.any():
        return prompts.sum() * 0., {"full": full.sum(), "pure": pure.sum(), "k": 0}
    # The data has one event class per clip. Never read pure clips' source labels.
    p = F.normalize(prompts[labels[full, 0], :2], dim=-1)
    features = F.normalize(torch.stack((vision.detach().mean(1), audio.detach().mean(1)), 1), dim=-1)
    positive = (p * features[full]).sum(-1)
    candidates = torch.einsum("imd,jmd->ijm", p, features[pure])
    k = min(2, candidates.size(1))
    chosen = candidates.detach().mean(-1).topk(k, dim=1).indices
    negative = candidates.gather(1, chosen.unsqueeze(-1).expand(-1, -1, 2)).mean(1)
    loss = .1071 * .25 * F.relu(.20 - positive + negative).sum(-1).mean()
    return loss, {"full": full.sum(), "pure": pure.sum(), "k": k,
                  "positive_cos": positive.detach().mean(), "negative_cos": negative.detach().mean()}


def agreement_scores(scores, audio, vision, valid, bg, *, enabled, evidence=None):
    """D. Compare the same foreground candidate in each modality, within one second."""
    with torch.no_grad():
        fg = _foreground(scores, bg)
        best, indices = fg.topk(2, dim=-1)
        winner = indices[..., :1]
        usable = valid.squeeze(-1).bool() & best[..., 0].gt(best[..., 1])
        gaps = []
        for key, similarity in (("audio", audio), ("vision", vision)):
            values = _foreground(similarity, bg)
            span = values.amax(-1) - values.amin(-1)
            usable &= span.ge(1e-6)
            own = values.gather(-1, winner).squeeze(-1)
            rival = values.scatter(-1, winner, -torch.inf).amax(-1)
            gaps.append((own - rival) / (span + 1e-6))
            if evidence is not None:
                top, ids = values.topk(2, dim=-1)
                evidence[key + "_fg_ids"] = ids + ids.ge(bg).long()
                evidence[key + "_fg_scores"] = top
                evidence[key + "_bg_score"] = similarity[..., bg]
        delta = (.5 * torch.minimum(*gaps)).clamp(-.10, .10).masked_fill(~usable, 0.)
        if not enabled:
            delta.zero_()
        if evidence is not None:
            evidence.update(pre_bg_pred=scores.argmax(-1), pre_bg_score=scores[..., bg],
                            bg_delta=delta, pre_fg_gap=best[..., 0] - scores[..., bg],
                            fg_gap=best[..., 0] - scores[..., bg] + delta,
                            av_valid=valid.squeeze(-1).bool().expand_as(delta))
    if not enabled:
        return scores
    adjusted = scores.clone()
    adjusted[..., bg] = scores[..., bg] - delta
    return adjusted


def easy_background_ce(scores, labels, bg, scale, pure_weight):
    """E. Discount only easy background, keeping the original total weight."""
    with torch.no_grad():
        lead = scores[..., bg] - _foreground(scores, bg).amax(-1)
        discount = .75 * (lead / .20).clamp(0, 1) * labels.eq(bg)
        weight = _second_weights(lead, labels, bg, pure_weight)
    ce = F.cross_entropy(scores.transpose(1, 2) * scale, labels, reduction="none")
    loss = (weight * (1 - discount) * ce).sum() / (scale * weight.sum())
    stats = {"weight": weight.sum(), "removed": (weight * discount).sum()}
    for part, mask in regions(labels, bg).items():
        stats[part + "_discounted"] = (discount.gt(0) & mask).sum()
        stats[part + "_removed"] = (weight * discount * mask).sum()
    return loss, stats
