"""mAP evaluation, written from scratch so I know exactly what's being measured.

Follows the VOC protocol: greedy matching by score, objects marked
"difficult" are ignored (neither TP nor FP), all-point interpolated AP
(the VOC2010+ way, not the old 11-point one). IoU uses continuous coords,
no +1 like the original MATLAB devkit, so numbers can differ slightly.
"""
from __future__ import annotations

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N,4) and b (M,4). Returns (N, M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """Area under the PR curve after making precision monotonically decreasing."""
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[0.0], precision, [0.0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


def class_ap(dets, gts, cls: int, iou_thr: float) -> float:
    """dets: {image_id: (K,6) [x1,y1,x2,y2,score,cls]}
    gts:  {image_id: (boxes, labels, difficult)}
    Returns nan if the class has no non-difficult ground truth.
    """
    gt_boxes, gt_diff, used = {}, {}, {}
    n_pos = 0
    for img_id, (boxes, labels, difficult) in gts.items():
        m = labels == cls
        gt_boxes[img_id] = boxes[m]
        gt_diff[img_id] = difficult[m]
        used[img_id] = np.zeros(m.sum(), dtype=bool)
        n_pos += int((~difficult[m]).sum())
    if n_pos == 0:
        return float("nan")

    rows = []
    for img_id, d in dets.items():
        d = np.asarray(d).reshape(-1, 6)
        for row in d[d[:, 5] == cls]:
            rows.append((row[4], img_id, row[:4]))
    if not rows:
        return 0.0
    rows.sort(key=lambda r: -r[0])

    tp = np.zeros(len(rows))
    fp = np.zeros(len(rows))
    for k, (_, img_id, box) in enumerate(rows):
        g = gt_boxes.get(img_id)
        if g is None or len(g) == 0:
            fp[k] = 1
            continue
        ious = box_iou(box[None], g)[0]
        j = int(ious.argmax())
        if ious[j] >= iou_thr:
            if gt_diff[img_id][j]:
                continue  # ignored
            if not used[img_id][j]:
                tp[k] = 1
                used[img_id][j] = True
            else:
                fp[k] = 1  # duplicate
        else:
            fp[k] = 1

    tp, fp = np.cumsum(tp), np.cumsum(fp)
    recall = tp / n_pos
    precision = tp / np.maximum(tp + fp, 1e-12)
    return average_precision(recall, precision)


def evaluate(dets, gts, num_classes: int, iou_thrs=(0.5,)) -> dict:
    """Returns per-class AP table (classes x thresholds) plus mAP50 / mAP50-95."""
    table = np.array([[class_ap(dets, gts, c, t) for t in iou_thrs] for c in range(num_classes)])
    out = {"per_class": table, "iou_thrs": list(iou_thrs)}
    if 0.5 in iou_thrs:
        out["mAP50"] = float(np.nanmean(table[:, list(iou_thrs).index(0.5)]))
    out["mAP"] = float(np.nanmean(table))
    return out


COCO_THRS = tuple(np.round(np.arange(0.5, 0.96, 0.05), 2))
