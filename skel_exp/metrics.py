"""Same per-video F1 definition as upstream, now aggregated per sample."""
import numpy as np
from utils.eval_metrics import segment_level, event_level, extract_event


def evaluate_predictions(pred, labels, groups, num_classes):
    pred, labels = np.asarray(pred), np.asarray(labels)
    groups = np.asarray(groups)
    if pred.shape != labels.shape or pred.ndim != 2 or pred.shape[1] != 10:
        raise ValueError("OV-AVEBench metrics require matching [N,10] arrays")
    bg = num_classes - 1
    per_video = []
    short = {1: [0, 0], 2: [0, 0]}
    for p, y in zip(pred, labels):
        pm, ym = np.eye(num_classes)[p].T, np.eye(num_classes)[y].T
        per_video.append([float((p == y).mean()), segment_level(pm, ym), event_level(pm, ym)])
        for c in np.unique(y):
            if c == bg:
                continue
            for event in extract_event((y == c).astype(int), int(c)):
                length = int(event.sum())
                if length in short:
                    short[length][1] += 1
                    predictions = extract_event((p == c).astype(int), int(c))
                    short[length][0] += any((event * q).sum() >= 0.5 * (event + q - event*q).sum() for q in predictions)
    per_video = np.asarray(per_video, dtype=float)
    result = {}
    for name, mask in (("total", np.ones(len(pred), dtype=bool)), ("seen", groups == "close"), ("unseen", groups == "open")):
        if not mask.any():
            result[name] = {"n": 0, "acc": None, "seg": None, "eve": None, "avg": None}
            continue
        values = per_video[mask].mean(0)
        result[name] = {"n": int(mask.sum()), **dict(zip(("acc", "seg", "eve"), values.tolist())), "avg": float(values.mean())}
    fg, bg_mask = labels != bg, labels == bg
    unseen_fg = fg & (groups == "open")[:, None]
    ratio = lambda values, mask: float(values[mask].mean()) if mask.any() else None
    result["diagnostics"] = {
        "unseen_foreground_to_background": ratio(pred == bg, unseen_fg),
        "background_false_positive": ratio(pred != bg, bg_mask),
        "foreground_accuracy": ratio(pred == labels, fg),
        "short_event_recall": {str(k): {"matched": v[0], "count": v[1], "recall": v[0]/v[1] if v[1] else None} for k, v in short.items()},
    }
    return result, per_video
