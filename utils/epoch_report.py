"""Evaluation diagnostics only. Official scores and checkpoint selection stay in train.py."""
import csv
from pathlib import Path

import numpy as np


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

    def pct(values):
        return round(float(values.mean()) * 100, 4) if values.size else ""

    row = {
        "videos": len(truth),
        "fg_one_second_holes": int(holes.sum()),
        "pure_bg_false_alarm_pct": pct((~correct[pure_bg]).any(axis=1)),
        "singleton_recall_pct": pct(correct[singleton]),
        "one_second_pause_filled_pct": pct(filled[pauses]),
    }
    # Subsets are video means over the original full vocabulary.
    acc = correct.mean(axis=1)
    for name, flag in (("seen", "close"), ("unseen", "open")):
        selected = split == flag
        for key, values in (("acc", acc), ("seg_f1", seg), ("event_f1", event),
                            ("avg", (acc + seg + event) / 3)):
            row[f"{name}_{key}_pct"] = pct(values[selected])
    return row


def save_epoch_report(directory, epoch, batches, meta, bg, total):
    """Save the per-video evidence and append one summary row per evaluation."""
    ids, pred, truth, margin, seg, event = (np.concatenate(parts) for parts in zip(*batches))
    by_id = dict(zip(meta["vid_name"], meta["cls_type"]))
    split = np.asarray([by_id[vid] for vid in ids])
    directory = Path(directory)
    np.savez_compressed(directory / f"predictions_{epoch:02d}.npz",
                        vid_name=ids, cls_type=split, pred=pred, truth=truth, bg_id=bg,
                        top2_gap=margin, seg_f1=seg, event_f1=event)
    acc, seg_avg, event_avg = total
    row = {"epoch": epoch, "acc_pct": 100 * acc, "seg_f1_pct": 100 * seg_avg,
           "event_f1_pct": 100 * event_avg, "avg_pct": 100 * ((acc + seg_avg + event_avg) / 3)}
    row.update(diagnostics(pred, truth, bg, split, seg, event))
    with (directory / "epoch_metrics.csv").open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
