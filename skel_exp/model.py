"""Model construction, trainable scope and cache-safe text encoding."""
from contextlib import contextmanager
import torch
from imagebind_finetune.models.imagebind_model import imagebind_huge, ImageBindModel


FROZEN_PREFIXES = ("modality_preprocessors.", "modality_trunks.", "modality_heads.", "modality_postprocessors.")


def build_model(cfg, pretrained_path=None, tiny=False):
    options = dict(tattn_flag=True, sa_layer_num=1, xa_layer_num=1, hid_dim=256,
                   d_ff=512, head_num=1, dropout=0.1, use_adj_in_attn=cfg.temporal_adjacency,
                   use_mask_in_attn=bool(cfg.temporal_window), win_size=cfg.temporal_window or 5,
                   manifold_align_flag=cfg.pse_enabled, manifold_token_num=cfg.prompt_tokens,
                   use_cluster_module=cfg.cluster_enabled, spatial_av_attn_layer_ids=([], []), sattn_flag="none")
    if tiny:
        options.update(hid_dim=16, d_ff=32, feat_dim=32, out_embed_dim=32)
        for modality in ("vision", "audio", "text", "depth", "thermal", "imu"):
            options.update({f"{modality}_embed_dim": 32, f"{modality}_num_blocks": 1, f"{modality}_num_heads": 4})
        model = ImageBindModel(**options)
    else:
        model = imagebind_huge(pretrained=True, pretrained_path=pretrained_path, **options)
    model.exp_options = cfg.to_dict()
    model.temporal_av_layer.use_cross_attention = cfg.temporal_cross_attention
    # Drop unused frozen modality branches after validating/loading the checkpoint.
    for name in ("modality_preprocessors", "modality_trunks", "modality_heads", "modality_postprocessors"):
        modules = getattr(model, name)
        for key in list(modules):
            if key not in ("vision", "audio", "text"):
                del modules[key]
    for name, param in model.named_parameters():
        trainable = not name.startswith(FROZEN_PREFIXES) and not name.startswith(("alpha_", "beta_"))
        if not cfg.temporal_cross_attention and ("a_xa_blocks" in name or "v_xa_blocks" in name):
            trainable = False
        if not cfg.temporal_adjacency and ".loc_adj." in name:
            trainable = False
        # These parameters have no forward contribution in the selected setting.
        if not cfg.temporal_window and name.endswith(".self_attn.alpha"):
            trainable = False
        param.requires_grad_(trainable)
    return model


def set_training(model, cfg):
    model.train()
    if cfg.frozen_backbone_eval:
        for name in ("modality_preprocessors", "modality_trunks", "modality_heads", "modality_postprocessors"):
            getattr(model, name).eval()


@torch.no_grad()
def text_prototypes(model, tokens):
    model.eval()
    enhanced = model({"text": tokens})["text"].float()
    old = model.manifold_align_flag
    try:
        model.manifold_align_flag = False
        original = model({"text": tokens})["text"].float()
    finally:
        model.manifold_align_flag = old
    return enhanced, original


def delta_state(model):
    return {k: v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith(FROZEN_PREFIXES)}


def load_delta(model, state):
    expected = {k for k in model.state_dict() if not k.startswith(FROZEN_PREFIXES)}
    if expected != set(state):
        raise ValueError(f"Checkpoint model mismatch: missing={expected-set(state)}, extra={set(state)-expected}")
    model.load_state_dict(state, strict=False)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.updates = 0
        self.shadow = {n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        for n,p in model.named_parameters():
            if n in self.shadow:
                if self.updates == 0:
                    self.shadow[n].copy_(p)
                else:
                    self.shadow[n].mul_(self.decay).add_(p, alpha=1-self.decay)
        self.updates += 1

    @contextmanager
    def apply(self, model):
        saved = {}
        with torch.no_grad():
            for n,p in model.named_parameters():
                if n in self.shadow:
                    saved[n] = p.detach().clone()
                    p.copy_(self.shadow[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for n,p in model.named_parameters():
                    if n in saved:
                        p.copy_(saved[n])

    def state_dict(self):
        return {"decay": self.decay, "updates": self.updates, "shadow": {n:p.cpu() for n,p in self.shadow.items()}}

    def load_state_dict(self, state, device):
        self.decay, self.updates = state["decay"], state["updates"]
        self.shadow = {n:p.to(device) for n,p in state["shadow"].items()}
