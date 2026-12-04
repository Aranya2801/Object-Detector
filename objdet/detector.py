"""Thin wrapper around an ultralytics YOLO model.

Returns plain numpy arrays so the eval code doesn't depend on ultralytics.
"""
from __future__ import annotations

import numpy as np

from .voc import COCO_TO_VOC, VOC_CLASSES


class Detector:
    def __init__(self, weights: str = "yolo11n.pt", imgsz: int = 640, device: str | None = None):
        from ultralytics import YOLO  # imported here so tests don't need torch

        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.device = device
        names = self.model.names
        # coco class id -> voc class id (or -1 if the class isn't in VOC)
        self._to_voc = np.full(len(names), -1, dtype=np.int64)
        for i, n in names.items():
            if n in COCO_TO_VOC:
                self._to_voc[i] = VOC_CLASSES.index(COCO_TO_VOC[n])

    def __call__(self, img_bgr, conf: float = 0.25, iou: float = 0.7, max_det: int = 300):
        """Raw COCO-class detections: (K, 6) [x1, y1, x2, y2, score, coco_cls]."""
        r = self.model.predict(img_bgr, imgsz=self.imgsz, conf=conf, iou=iou,
                               max_det=max_det, device=self.device, verbose=False)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            return np.zeros((0, 6), np.float32)
        return np.concatenate(
            [b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], axis=1
        ).astype(np.float32)

    def to_voc(self, dets: np.ndarray) -> np.ndarray:
        """Keep only VOC classes and relabel them to VOC ids."""
        if len(dets) == 0:
            return dets
        voc = self._to_voc[dets[:, 5].astype(np.int64)]
        keep = voc >= 0
        out = dets[keep].copy()
        out[:, 5] = voc[keep]
        return out
