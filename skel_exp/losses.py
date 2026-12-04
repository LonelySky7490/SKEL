import torch
import torch.nn.functional as F
from .scoring import scores_from_embeddings


def classification_loss(logits, labels, cfg, class_weights=None):
    ce = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none", label_smoothing=cfg.label_smoothing)
    if cfg.focal_gamma:
        pt = logits.log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1).exp()
        ce = ce * (1 - pt).pow(cfg.focal_gamma)
    if class_weights is not None:
        weights = class_weights[labels]
        return (ce * weights).sum() / weights.sum().clamp_min(1e-8)
    return ce.mean()


def build_centers(labels, bank, cfg):
    """bank is [train classes, D], with NaNs only for omitted/unavailable IDs."""
    if bank is None or not cfg.cluster_enabled:
        return {}, None, None
    centers = bank[labels].nan_to_num()
    fg = (labels != bank.size(0)-1) & torch.isfinite(bank[labels]).all(-1)
    # Original implementation samples on CPU; preserve the RNG source.
    keep_v = (torch.rand(labels.size(0)) > cfg.center_dropout).to(labels.device)
    keep_a = (torch.rand(labels.size(0)) > cfg.center_dropout).to(labels.device)
    valid_v, valid_a = fg & keep_v[:, None], fg & keep_a[:, None]
    inputs = {"raw_guide_centers": centers * valid_v[..., None],
              "raw_audio_guide_centers": centers * valid_a[..., None],
              "valid_centers_v": valid_v, "valid_centers_a": valid_a,
              "foreground_mask": fg}
    return inputs, centers, fg


def all_losses(model, outputs, labels, categories, cfg, centers=None, center_mask=None,
               progress=0.0, class_weights=None):
    zero = outputs["text"].sum() * 0.0
    teacher_logits = scores_from_embeddings(outputs, cfg)
    student_logits = scores_from_embeddings(outputs, cfg, student=True)
    ce_t = classification_loss(teacher_logits, labels, cfg, class_weights)
    ce_s = classification_loss(student_logits, labels, cfg, class_weights)
    cls = (ce_t + cfg.student_ce_weight * ce_s) / (1 + cfg.student_ce_weight)
    aux = outputs.get("aux_loss", zero)
    guide = zero
    bg_id = outputs["text"].size(0) - 1
    fg, bg = labels != bg_id, labels == bg_id
    prompts = outputs.get("prompts_proj")
    if prompts is not None:
        selected = prompts[categories]
        valid = fg.any(1) & bg.any(1) & (categories != bg_id)
        guide_terms = []
        for key, index in (("vision", 0), ("audio", 1)):
            features = outputs[key].detach()
            positive = (features * fg[..., None]).sum(1) / fg.sum(1, keepdim=True).clamp_min(1)
            negative = (features * bg[..., None]).sum(1) / bg.sum(1, keepdim=True).clamp_min(1)
            pos = F.cosine_similarity(selected[:, index].float(), positive.float(), dim=-1)
            neg = F.cosine_similarity(selected[:, index].float(), negative.float(), dim=-1)
            guide_terms.append(((F.relu(cfg.guide_margin - pos + neg) + 1 - pos) * valid).sum() / valid.sum().clamp_min(1))
        guide = sum(guide_terms)
    center = zero
    if centers is not None and center_mask.any():
        for key, projector in (("video_features_for_cl", model.cluster_proj),
                               ("audio_features_for_cl", model.audio_cluster_proj)):
            target = F.normalize(projector(centers).float(), dim=-1)
            if cfg.center_stopgrad:
                target = target.detach()
            diff = (outputs[key].float() - target).square().sum(-1)
            center = center + 0.5 * (diff * center_mask).sum() / center_mask.sum().clamp_min(1)
    kd = zero
    if cfg.cluster_enabled:
        for key in ("audio", "vision"):
            student, teacher = outputs[key + "_student"].float(), outputs[key].detach().float()
            kd = kd + (F.mse_loss(student, teacher) if cfg.kd_type == "mse" else
                       (1 - F.cosine_similarity(student, teacher, dim=-1)).mean())
    ramp = min(1.0, progress / cfg.aux_warmup_fraction) if cfg.aux_warmup_fraction else 1.0
    parts = {"classification": cls, "teacher_ce": ce_t, "student_ce": ce_s,
             "aux": aux, "guide": guide, "center": center, "kd": kd}
    weighted = {"classification": cls, "aux": cfg.aux_weight * ramp * aux,
                "guide": cfg.guide_weight * guide, "center": cfg.center_weight * center,
                "kd": cfg.kd_weight * kd}
    return sum(weighted.values()), parts, weighted, student_logits
