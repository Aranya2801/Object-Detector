import numpy as np
import pytest

from objdet.metrics import average_precision, box_iou, class_ap, evaluate


def test_iou_basic():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]])
    iou = box_iou(a, b)[0]
    assert iou[0] == pytest.approx(1.0)
    assert iou[1] == pytest.approx(25 / 175)
    assert iou[2] == 0.0


def test_ap_perfect_and_empty():
    assert average_precision(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == pytest.approx(1.0)
    assert average_precision(np.array([]), np.array([])) == 0.0


def _gt(boxes, labels, difficult=None):
    boxes = np.array(boxes, float).reshape(-1, 4)
    labels = np.array(labels)
    difficult = np.zeros(len(labels), bool) if difficult is None else np.array(difficult)
    return boxes, labels, difficult


def test_perfect_detections_give_ap_1():
    gts = {"a": _gt([[0, 0, 10, 10], [20, 20, 40, 40]], [0, 0])}
    dets = {"a": np.array([[0, 0, 10, 10, 0.9, 0], [20, 20, 40, 40, 0.8, 0]])}
    assert class_ap(dets, gts, 0, 0.5) == pytest.approx(1.0)


def test_duplicate_is_false_positive():
    gts = {"a": _gt([[0, 0, 10, 10]], [0])}
    dets = {"a": np.array([[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 0]])}
    # first one is TP at recall 1, so AP is still 1 even with the duplicate after it
    assert class_ap(dets, gts, 0, 0.5) == pytest.approx(1.0)
    # if the duplicate scores higher than a second real match, precision drops
    gts = {"a": _gt([[0, 0, 10, 10], [50, 50, 60, 60]], [0, 0])}
    dets = {"a": np.array([[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 0], [50, 50, 60, 60, 0.7, 0]])}
    # PR points: (0.5, 1), (0.5, 0.5), (1.0, 0.667) -> 0.5*1 + 0.5*0.667
    assert class_ap(dets, gts, 0, 0.5) == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_difficult_objects_are_ignored():
    gts = {"a": _gt([[0, 0, 10, 10], [50, 50, 60, 60]], [0, 0], [False, True])}
    dets = {"a": np.array([[50, 50, 60, 60, 0.95, 0], [0, 0, 10, 10, 0.9, 0]])}
    # hitting the difficult box is neither TP nor FP
    assert class_ap(dets, gts, 0, 0.5) == pytest.approx(1.0)


def test_missing_class_is_nan_and_skipped_in_mean():
    gts = {"a": _gt([[0, 0, 10, 10]], [0])}
    dets = {"a": np.array([[0, 0, 10, 10, 0.9, 0]])}
    out = evaluate(dets, gts, num_classes=3)
    assert np.isnan(out["per_class"][1, 0])
    assert out["mAP50"] == pytest.approx(1.0)


def test_iou_threshold_matters():
    gts = {"a": _gt([[0, 0, 10, 10]], [0])}
    dets = {"a": np.array([[0, 0, 10, 7, 0.9, 0]])}  # IoU 0.7
    assert class_ap(dets, gts, 0, 0.5) == pytest.approx(1.0)
    assert class_ap(dets, gts, 0, 0.75) == 0.0


def test_line_counter_counts_each_track_once():
    from objdet.counter import LineCounter

    c = LineCounter((0, 100), (200, 100))
    # track 1 walks down across the line, wobbles back and forth, track 2 walks up
    for y in (80, 95, 105, 98, 110, 130):
        c.update([1], np.array([[40, y - 30, 60, y]]))
    for y in (130, 110, 90, 70):
        c.update([2], np.array([[140, y - 30, 160, y]]))
    # "in" = moving to larger y here. track 1: down once, back up once (the
    # second downward crossing is a repeat and is ignored). track 2: up once.
    assert (c.n_in, c.n_out) == (1, 2)
    # something crossing outside the segment doesn't count
    for y in (80, 120):
        c.update([3], np.array([[290, y - 30, 310, y]]))
    assert c.n_in + c.n_out == 3
