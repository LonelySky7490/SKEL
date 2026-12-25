"""Evaluation diagnostics only. Official scores and checkpoint selection stay in train.py."""
import csv
from pathlib import Path

import numpy as np


def score_evidence(scores, labels, bg, before_vote=None, voted=None, guarded=None):
    """Small post-prediction summaries, never fed into model or checkpoint selection."""
    scores = scores.detach()
    other = scores.clone()
    other[..., bg] = -float("inf")
    other.scatter_(-1, labels.unsqueeze(-1), -float("inf"))
    result = {
        "true_score": scores.gather(-1, labels.unsqueeze(-1)).squeeze(-1).cpu().numpy(),
        "bg_score": scores[..., bg].cpu().numpy(),
        "best_other_fg_score": other.amax(dim=-1).cpu().numpy(),
    }
    if before_vote is not None:
        result["pre_vote_pred"] = before_vote.argmax(-1).cpu().numpy()
    if voted is not None:
        result["atv_pred"] = voted.argmax(-1).cpu().numpy()
    if guarded is not None:
        result["atvn_pred"] = guarded.argmax(-1).cpu().numpy()
    return result


def diagnostics(pred, truth, bg, split, seg, event):
    """Count errors on full ten-second sequences, including singleton events at either end."""
    fg = truth != bg
    correct = pred == truth
    pure_bg = ~fg.any(axis=1)
    padded = np.pad(fg, ((0, 0), (1, 1)))
    singleton = fg & ~padded[:, :-2] & ~padded[:, 2:]
    middle = (truth[:, 1:-1] == truth[:, :-2]) & (truth[:, 1:-1] == truth[:, 2:])
    holes = (middle & fg[:, 1:-1] & correct[:, :-2] & ~correct[:, 1:-1] & correct[:, 2:])
    pauses = fg[:, :-2] & ~fg[:, 1:-1] & fg[:, 2:] & (truth[:, :-2] == truth[:, 2:])
    filled = pauses & (pred[:, 1:-1] == truth[:, :-2]) & correct[:, :-2] & correct[:, 2:]
    pred_change = pred[:, 1:] != pred[:, :-1]
    true_change = truth[:, 1:] != truth[:, :-1]
    extra_change = pred_change & ~true_change
    bg_flip = (pred[:, 1:] == bg) != (pred[:, :-1] == bg)
    full_fg = fg.all(axis=1)
    perfect = correct.all(axis=1)
    duration = fg.sum(axis=1)

    def pct(values):
        return round(float(values.mean()) * 100, 4) if values.size else ""

    row = {
        "videos": len(truth),
        "fg_to_bg_pct": pct(pred[fg] == bg),
        "bg_to_fg_pct": pct(pred[~fg] != bg),
        "fg_wrong_class_pct": pct((~correct & (pred != bg))[fg]),
        "event_videos_hit": int((fg & correct).any(axis=1).sum()),
        "event_videos_all_bg": int(((pred == bg).all(axis=1) & ~pure_bg).sum()),
        "fg_one_second_holes": int(holes.sum()),
        "pure_bg_false_alarm_pct": pct((~correct[pure_bg]).any(axis=1)),
        "singleton_recall_pct": pct(correct[singleton]),
        "one_second_pause_filled_pct": pct(filled[pauses]),
        "extra_transitions": int(extra_change.sum()),
        "extra_bg_fg": int((extra_change & bg_flip).sum()),
        "missed_transitions": int((true_change & ~pred_change).sum()),
        "full_perfect": int((full_fg & perfect).sum()),
        "pure_perfect": int((pure_bg & perfect).sum()),
    }
    # Subsets are video means over the original full vocabulary.
    acc = correct.mean(axis=1)
    per_video = (acc + seg + event) / 3
    unseen = split == "open"
    for key, mask in (("full_fg", full_fg), ("mixed", ~pure_bg & ~full_fg),
                      ("pure_bg", pure_bg), ("unseen_full_fg", unseen & full_fg),
                      ("unseen_1to6", unseen & (duration >= 1) & (duration <= 6)),
                      ("unseen_7to9", unseen & (duration >= 7) & (duration <= 9))):
        row[f"{key}_avg_pct"] = pct(per_video[mask])
    row["event_videos_event_f1_pct"] = pct(event[~pure_bg])
    for name, flag in (("seen", "close"), ("unseen", "open")):
        selected = split == flag
        # Evaluate SKEL's foreground/background hypothesis separately for
        # each split. Only ground-truth foreground seconds enter the first two.
        positive = selected[:, None] & fg
        negative = selected[:, None] & ~fg
        row[name + "_fg_to_bg_pct"] = pct(pred[positive] == bg)
        row[name + "_fg_correct_pct"] = pct(correct[positive])
        row[name + "_bg_to_fg_pct"] = pct(pred[negative] != bg)
        for key, values in (("acc", acc), ("seg_f1", seg), ("event_f1", event),
                            ("avg", (acc + seg + event) / 3)):
            row[f"{name}_{key}_pct"] = pct(values[selected])
    return row


def competition_diagnostics(pred, truth, bg, extra):
    """Offline checks on completed predictions. No thresholds go back to the model."""
    fg = truth != bg
    top = fg & (extra["true_score"] > extra["best_other_fg_score"])
    gap = extra["fg_gap"]
    positive, negative = gap[fg], np.sort(gap[~fg])
    row = {
        "only_bg_seconds": int((top & (pred == bg)).sum()),
        "bg_false_positive_seconds": int(((~fg) & (pred != bg)).sum()),
        "topfg_pct": 100 * top.sum() / max(1, fg.sum()),
        "fg_gap_mean": positive.mean() if positive.size else "",
        "bg_gap_mean": negative.mean() if negative.size else "",
        "gap_auc_pct": "", "hit_at_4708_fp_pct": "",
        "av_valid_pct": 100 * extra["av_valid"].mean(),
        "av_agree_pct": 100 * (extra["audio_fg_ids"][..., 0] == extra["vision_fg_ids"][..., 0]).mean(),
        "bg_lowered": int((extra["bg_delta"] > 0).sum()),
        "bg_raised": int((extra["bg_delta"] < 0).sum()),
    }
    if positive.size and negative.size:
        left = np.searchsorted(negative, positive, side="left")
        right = np.searchsorted(negative, positive, side="right")
        row["gap_auc_pct"] = 50 * (left + right).mean() / negative.size
        # R6D E5 had 4708 FP seconds. Compare only on the full split, without
        # breaking a tie at the cutoff or changing the official predictions.
        if negative.size == 22380 and positive.size == 35820 and negative[-4709] < negative[-4708]:
            cutoff = (float(negative[-4709]) + float(negative[-4708])) / 2
            row["hit_at_4708_fp_pct"] = 100 * (top & (gap.astype(np.float64) > cutoff)).sum() / positive.size
    return row


def round9_diagnostics(pred, truth, bg, split, extra, seen_ids):
    """All counts are computed after prediction and never participate in training."""
    fg = truth != bg
    miss = fg & (pred == bg)
    top = extra["true_score"] > extra["best_other_fg_score"]
    wrong = fg & (pred != bg) & (pred != truth)
    same_wrong = (pred[:, :, None] == pred[:, None, :]) & wrong[:, None, :]
    repeated = wrong & (same_wrong.sum(axis=-1) >= 2)
    middle = ((truth[:, :-2] == truth[:, 1:-1]) & (truth[:, 2:] == truth[:, 1:-1])
              & (pred[:, :-2] == truth[:, :-2]) & (pred[:, 2:] == truth[:, 2:]))
    event_id = np.where(fg, truth, bg + 1).min(1)
    pauses = ~fg & fg.any(1, keepdims=True)
    unseen = (split == "open")[:, None]
    if seen_ids is None:
        raise ValueError("R9 diagnostics require seen IDs from the training vocabulary")
    return {
        "unseen_full_topfg_missed": int((unseen[:, 0] & (fg & top).all(1) & miss.any(1)).sum()),
        "fg_holes_to_bg": int((middle & miss[:, 1:-1]).sum()),
        "fg_holes_to_wrong": int((middle & wrong[:, 1:-1]).sum()),
        "pause_to_event": int((pauses & (pred == event_id[:, None])).sum()),
        "wrong_fg_seconds": int(wrong.sum()),
        "repeated_wrong_fg_seconds": int(repeated.sum()),
        "constant_wrong_fg_videos": int((wrong.all(1) & (pred == pred[:, :1]).all(1)).sum()),
        "unseen_to_seen_seconds": int((wrong & unseen & np.isin(pred, seen_ids)).sum()),
    }


def save_epoch_report(directory, epoch, batches, meta, bg, total, evidence_batches=None, *, seen_ids=None):
    """Save the per-video evidence and append one summary row per evaluation."""
    ids, pred, truth, margin, seg, event = (np.concatenate(parts) for parts in zip(*batches))
    by_id = dict(zip(meta["vid_name"], meta["cls_type"]))
    split = np.asarray([by_id[vid] for vid in ids])
    directory = Path(directory)
    extra = {}
    if evidence_batches:
        extra = {key: np.concatenate([b[key] for b in evidence_batches])
                 for key in evidence_batches[0]}
    np.savez_compressed(directory / f"predictions_{epoch:02d}.npz",
                        vid_name=ids, cls_type=split, pred=pred, truth=truth, bg_id=bg,
                        top2_gap=margin, seg_f1=seg, event_f1=event, **extra)
    acc, seg_avg, event_avg = total
    row = {"epoch": epoch, "acc_pct": 100 * acc, "seg_f1_pct": 100 * seg_avg,
           "event_f1_pct": 100 * event_avg, "avg_pct": 100 * ((acc + seg_avg + event_avg) / 3)}
    row.update(diagnostics(pred, truth, bg, split, seg, event))
    if "true_score" in extra and "best_other_fg_score" in extra:
        top_fg = (extra["true_score"] > extra["best_other_fg_score"]).all(axis=1)
        row["full_topfg_but_missed"] = int(
            ((truth != bg).all(axis=1) & top_fg & (pred == bg).any(axis=1)).sum())
    # Preserve the original total change counters. Isolate each additional
    # stage under the SAME weights, without changing checkpoint selection.
    def count_changes(prefix, before, after):
        row[prefix + "_changed"] = int((before != after).sum())
        row[prefix + "_fixed"] = int(((before != truth) & (after == truth)).sum())
        row[prefix + "_broken"] = int(((before == truth) & (after != truth)).sum())

    if "pre_bg_pred" in extra:
        count_changes("bg_rule", extra["pre_bg_pred"], pred)
        row.update(competition_diagnostics(pred, truth, bg, extra))
    if "top_fg_id" in extra:
        row.update(round9_diagnostics(pred, truth, bg, split, extra, seen_ids))
    if "pre_vote_pred" in extra:
        count_changes("vote", extra["pre_vote_pred"], pred)
    if "atv_pred" in extra:
        count_changes("guard", extra["atv_pred"], extra.get("atvn_pred", pred))
    if "atvn_pred" in extra:
        count_changes("path", extra["atvn_pred"], pred)
    with (directory / "epoch_metrics.csv").open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
