"""One score path for teacher, student, validation and postprocessing."""
import torch
import torch.nn.functional as F


def similarities(features, text):
    return F.normalize(features.float(), dim=-1) @ F.normalize(text.float(), dim=-1).T


def fusion_logits(audio, vision, cfg):
    a, v = audio.float(), vision.float()
    if cfg.fusion == "legacy":
        scores = torch.sqrt(F.relu(a * v))
    elif cfg.fusion == "rectified":
        scores = torch.sqrt(F.relu(a) * F.relu(v) + 1e-8)
    elif cfg.fusion == "mean":
        scores = (a + v) * 0.5
    else:
        raise ValueError(cfg.fusion)
    if cfg.logit_mode == "minmax":
        lo = scores.amin(-1, keepdim=True)
        return (scores - lo) / (scores.amax(-1, keepdim=True) - lo + 1e-8)
    return scores / cfg.temperature


def scores_from_embeddings(outputs, cfg, student=False):
    suffix = "_student" if student else ""
    a = similarities(outputs["audio" + suffix], outputs["text"])
    v = similarities(outputs["vision" + suffix], outputs["text"])
    return fusion_logits(a, v, cfg)


def smooth_and_bias(logits, eta=0.0, background_bias=0.0):
    z = logits.float()
    if eta:
        left = torch.cat((z[:, :1], z[:, :-1]), dim=1)
        right = torch.cat((z[:, 1:], z[:, -1:]), dim=1)
        z = (1 - eta) * z + eta * (left + right) / 2
    z = z.clone()
    z[..., -1] += background_bias
    return z


def blend_similarities(enhanced, original, prototype_cosine, rho):
    # Exactly equals cosine(feature, normalize((1-rho)*unit_P + rho*unit_base)).
    denom = ((1-rho)**2 + rho**2 + 2*rho*(1-rho)*prototype_cosine).clamp_min(1e-12).sqrt()
    return ((1-rho)*enhanced + rho*original) / denom
