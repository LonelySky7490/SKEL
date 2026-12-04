"""Strict experiment configuration; every behavior-changing value is recorded."""
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math


@dataclass
class TrainConfig:
    seed: int = 54321
    epochs: int = 10
    batch_size: int = 32
    eval_batch_size: int = 32
    lr: float = 2e-5
    clip_gradient: float = 0.8
    fusion: str = "legacy"
    logit_mode: str = "minmax"
    temperature: float = 0.1
    student_ce_weight: float = 0.0
    prompt_padding_mask: bool = False
    prompt_layout_fix: bool = False
    center_feature: str = "raw"
    center_key_mask: bool = False
    center_query_mask: bool = False
    center_stopgrad: bool = False
    exclude_background_cluster: bool = False
    cluster_normalize: bool = False
    num_clusters: int = 10
    prompt_tokens: int = 4
    center_dropout: float = 0.7
    cluster_enabled: bool = True
    pse_enabled: bool = True
    aux_weight: float = 124.6268
    aux_space: str = "pre"
    aux_warmup_fraction: float = 0.0
    guide_weight: float = 0.1071
    guide_margin: float = 0.5
    center_weight: float = 0.3318
    kd_weight: float = 0.2083
    kd_type: str = "mse"
    frozen_backbone_eval: bool = False
    scheduler: str = "constant"
    warmup_fraction: float = 0.1
    min_lr_ratio: float = 0.1
    optimizer: str = "adam"
    weight_decay: float = 0.0
    ema_decay: float = 0.0
    ema_start_fraction: float = 0.1
    temporal_window: int = 0
    temporal_adjacency: bool = False
    temporal_cross_attention: bool = False
    audio_window: str = "repeat1"
    weak_augmentation: bool = False
    class_weighting: str = "none"
    focal_gamma: float = 0.0
    label_smoothing: float = 0.0
    train_fraction: float = 1.0
    val_fraction: float = 1.0
    subset_seed: int = 1701
    amp: str = "none"
    # Used only by explicit synthetic tests, never by production manifests.
    synthetic: bool = False
    synthetic_samples: int = 12

    def validate(self):
        for field in fields(self):
            value=getattr(self,field.name)
            if isinstance(value,float) and not math.isfinite(value):raise ValueError(f'{field.name} must be finite')
            if field.type is bool and type(value) is not bool:raise ValueError(f'{field.name} must be a JSON boolean')
            if field.type is int and type(value) is not int:raise ValueError(f'{field.name} must be an integer')
        if self.clip_gradient<=0 or not 0<=self.min_lr_ratio<=1:raise ValueError('Invalid clipping or learning-rate ratio')
        if self.aux_space=='encoded' and not self.prompt_layout_fix:raise ValueError('Encoded aux requires prompt_layout_fix')
        if self.center_stopgrad and self.center_feature!='student':raise ValueError('Center stopgrad requires student features')
        choices = {"fusion": {"legacy", "rectified", "mean"},
                   "logit_mode": {"minmax", "temperature"},
                   "center_feature": {"raw", "student"},
                   "aux_space": {"pre", "encoded"}, "kd_type": {"mse", "cosine"},
                   "scheduler": {"constant", "cosine"}, "optimizer": {"adam", "adamw"},
                   "audio_window": {"repeat1", "context2"},
                   "class_weighting": {"none", "sqrt_inverse"},
                   "amp": {"none", "fp16", "bf16"}}
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"Invalid {name}: {getattr(self, name)!r}; allowed={allowed}")
        for name in ("batch_size", "eval_batch_size", "epochs", "num_clusters"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.prompt_tokens < 2 or self.temperature <= 0 or self.lr <= 0:
            raise ValueError("Require prompt_tokens >= 2, positive temperature and lr")
        for name in ("train_fraction", "val_fraction"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0,1]")
        for name in ("center_dropout", "ema_decay", "warmup_fraction", "ema_start_fraction", "aux_warmup_fraction"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be in [0,1)")
        for name in ("student_ce_weight", "aux_weight", "guide_weight", "center_weight", "kd_weight", "weight_decay", "focal_gamma"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.center_query_mask and not self.center_key_mask:
            raise ValueError("center_query_mask requires center_key_mask")
        if self.temporal_window not in (0, 3, 5):
            raise ValueError("temporal_window must be 0, 3 or 5")
        if not 0 <= self.label_smoothing < 1:
            raise ValueError("Invalid label_smoothing")
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown experiment options: {sorted(unknown)}")
        return cls(**data).validate()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def patched(base, changes):
    return TrainConfig.from_dict({**base, **changes}).to_dict()
