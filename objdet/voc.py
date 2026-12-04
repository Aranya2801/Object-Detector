"""Pascal VOC 2007 loading + the COCO -> VOC class mapping.

The detectors are trained on COCO, so VOC07 test is a held-out set for them.
All 20 VOC classes exist in COCO under slightly different names.
"""
from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

# COCO name (as ultralytics spells it) -> VOC name
COCO_TO_VOC = {
    "airplane": "aeroplane", "bicycle": "bicycle", "bird": "bird", "boat": "boat",
    "bottle": "bottle", "bus": "bus", "car": "car", "cat": "cat", "chair": "chair",
    "cow": "cow", "dining table": "diningtable", "dog": "dog", "horse": "horse",
    "motorcycle": "motorbike", "person": "person", "potted plant": "pottedplant",
    "sheep": "sheep", "couch": "sofa", "train": "train", "tv": "tvmonitor",
}


@dataclass
class Annotation:
    image_id: str
    path: Path
    boxes: np.ndarray            # (N, 4) x1 y1 x2 y2, pixels
    labels: np.ndarray           # (N,) index into VOC_CLASSES
    difficult: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))


def parse_xml(xml_path: Path, img_dir: Path) -> Annotation:
    root = ET.parse(xml_path).getroot()
    boxes, labels, diff = [], [], []
    for obj in root.iter("object"):
        name = obj.findtext("name").strip()
        bb = obj.find("bndbox")
        # VOC coords are 1-based, shift to 0-based
        x1, y1, x2, y2 = (float(bb.findtext(k)) - 1 for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append([x1, y1, x2, y2])
        labels.append(VOC_CLASSES.index(name))
        diff.append(obj.findtext("difficult", "0") == "1")
    image_id = xml_path.stem
    return Annotation(
        image_id=image_id,
        path=img_dir / f"{image_id}.jpg",
        boxes=np.array(boxes, dtype=np.float32).reshape(-1, 4),
        labels=np.array(labels, dtype=np.int64),
        difficult=np.array(diff, dtype=bool),
    )


def load_voc07_test(root: str | Path, n: int | None = None, seed: int = 0) -> list[Annotation]:
    """root = folder that contains VOCdevkit/. n picks a fixed random subset."""
    root = Path(root)
    voc = root / "VOCdevkit" / "VOC2007" if (root / "VOCdevkit").exists() else root
    ids = (voc / "ImageSets" / "Main" / "test.txt").read_text().split()
    if n is not None and n < len(ids):
        ids = sorted(random.Random(seed).sample(ids, n))
    return [parse_xml(voc / "Annotations" / f"{i}.xml", voc / "JPEGImages") for i in ids]
