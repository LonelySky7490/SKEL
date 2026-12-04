"""Finite, inspectable hypothesis space. Planning does not import PyTorch."""
from itertools import combinations, product
from .config import TrainConfig, canonical_hash, patched


CORE = {
    "C1_rectify": {"fusion": "rectified"},
    "C2_temperature": {"logit_mode": "temperature"},
    "C3_student_ce": {"student_ce_weight": 0.5},
    "C4_padding_mask": {"prompt_padding_mask": True},
    "C5_student_center": {"center_feature": "student"},
    "C6_center_mask": {"center_key_mask": True},
    "C7_fg_clusters": {"exclude_background_cluster": True},
    "C8_prompt_axis": {"prompt_layout_fix": True},
}
SECONDARY = {
    "S1_cosine_kd": {"kd_type": "cosine", "kd_weight": 0.3},
    "S2_aux_lower": {"aux_weight": 12.46268},
    "S3_aux_warmup": {"aux_warmup_fraction": 0.2},
    "S4_aux_encoded": {"aux_space": "encoded", "prompt_layout_fix": True},
    "S5_backbone_eval": {"frozen_backbone_eval": True},
    "S6_cosine_lr": {"scheduler": "cosine"},
    "S7_adamw": {"optimizer": "adamw", "weight_decay": 1e-4},
    "S8_ema": {"ema_decay": 0.99},
    "S9_center_stopgrad": {"center_feature": "student", "center_stopgrad": True},
    "S10_query_mask": {"center_key_mask": True, "center_query_mask": True},
    "S11_local_attention": {"temporal_window": 3},
    "S12_temporal_adjacency": {"temporal_adjacency": True},
    "S13_audio_context": {"audio_window": "context2"},
    "S14_weak_augmentation": {"weak_augmentation": True},
    "S15_class_balance": {"class_weighting": "sqrt_inverse"},
    "S16_focal": {"focal_gamma": 1.0},
    "S17_spherical_centers": {"cluster_normalize": True},
}
ALTERNATIVE = {"mean_fusion": {"fusion": "mean"}}
TUNING = {
    "temperature": [0.05, 0.1, 0.2],
    "student_ce_weight": [0.25, 0.5, 1.0],
    "aux_weight": [1.246268, 12.46268, 124.6268],
    "center_dropout": [0.5, 0.7, 0.9],
    "kd_weight": [0.1, 0.3, 1.0],
    "weight_decay": [0.0, 1e-4, 1e-3],
    "ema_decay": [0.99, 0.995],
    "temporal_window": [0, 3, 5],
}


def merged_factors(names):
    changes = {}
    for name in names:
        for key, value in {**CORE, **SECONDARY, **ALTERNATIVE}[name].items():
            if key in changes and changes[key] != value:
                raise ValueError(f"Incompatible factors {names}: {key}")
            changes[key] = value
    return changes


def candidate(base, names, family, changes=None):
    cfg = patched(base, changes if changes is not None else merged_factors(names))
    return {"id": family + "_" + canonical_hash(cfg)[:12], "family": family,
            "factors": list(names), "config": cfg}


def initial_candidates(base, profile="balanced"):
    """Every core singleton and exact pair, all-on and every leave-one-out.

    Full profile adds all 256 core combinations and every compatible secondary
    pair / core-secondary pair. Balanced profiles do not pretend to cover those.
    """
    if profile not in ("balanced", "full", "smoke"):
        raise ValueError(f"Unknown profile {profile}")
    rows = [candidate(base, [], "baseline")]
    if profile == "smoke":
        rows.append(candidate(base, ["C1_rectify", "C2_temperature", "C3_student_ce", "C4_padding_mask", "C5_student_center", "C6_center_mask"], "core"))
        return rows
    keys = list(CORE)
    sets = [s for n in (1, 2) for s in combinations(keys, n)]
    sets += [tuple(keys)] + [tuple(k for k in keys if k != leave) for leave in keys]
    if profile == "full":
        sets += [tuple(k for k, yes in zip(keys, bits) if yes) for bits in product((False, True), repeat=len(keys))]
    rows += [candidate(base, names, "core") for names in sets]
    rows += [candidate(base, [name], "secondary") for name in SECONDARY]
    # The alternative has its own single-factor control and compatible interactions.
    rows.append(candidate(base, ["mean_fusion"], "alternative", {"fusion": "mean"}))
    for key in CORE:
        if key != "C1_rectify":
            rows.append(candidate(base, ["mean_fusion",key], "alternative", {**CORE[key],"fusion":"mean"}))
    rows.append(candidate(base,["mean_fusion",*[k for k in CORE if k!='C1_rectify']],"alternative",
                          {**merged_factors([k for k in CORE if k!='C1_rectify']),"fusion":"mean"}))
    if profile == "full":
        for pair in combinations([*CORE, *SECONDARY], 2):
            if all(x in CORE for x in pair):
                continue
            try:
                rows.append(candidate(base, pair, "extended_pair"))
            except ValueError:
                continue
    unique = {}
    for row in rows:
        unique.setdefault((canonical_hash(row["config"]), tuple(sorted(row["factors"]))), row)
    return list(unique.values())


def interaction_candidates(base, ranked, max_secondary=4, max_core=2):
    """Retain top factors even when singleton gain is negative, testing interactions."""
    cores = [r for r in ranked if r["family"] in ("core", "alternative")][:max_core]
    secondary = [r for r in ranked if r["family"] == "secondary"][:max_secondary]
    rows = []
    for c in cores:
        for s in secondary:
            rows.append(candidate(base, c["factors"] + s["factors"], "interaction"))
    for a, b in combinations(secondary, 2):
        rows.append(candidate(base, a["factors"] + b["factors"], "interaction"))
    if cores and secondary:
        union = list(dict.fromkeys(cores[0]["factors"] + [n for s in secondary for n in s["factors"]]))
        rows.append(candidate(base, union, "interaction"))
        for n in union:
            rows.append(candidate(base, [x for x in union if x != n], "interaction"))
    return rows


def tuning_candidates(winner):
    cfg = winner["config"]
    enabled = {
        "temperature": cfg["logit_mode"] == "temperature",
        "student_ce_weight": cfg["student_ce_weight"] > 0,
        "aux_weight": cfg["pse_enabled"], "center_dropout": cfg["cluster_enabled"],
        "kd_weight": cfg["kd_type"] == "cosine",
        "weight_decay": cfg["optimizer"] == "adamw",
        "ema_decay": cfg["ema_decay"] > 0, "temporal_window": cfg["temporal_window"] > 0,
    }
    return [candidate(cfg, winner["factors"] + [f"{key}={value}"], "tuning", {key: value})
            for key, values in TUNING.items() if enabled[key]
            for value in values if value != cfg[key]]
