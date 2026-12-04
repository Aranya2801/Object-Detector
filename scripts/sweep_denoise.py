"""Sweep the NLM strength h = k * estimated_sigma, on calibration images only.

Gaussian noise and low-light (Poisson) noise turned out to want quite
different k, so this picks one for each path in restore.py.

    python scripts/sweep_denoise.py --voc data --n 80
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from objdet.corruptions import corrupt  # noqa: E402
from objdet.detector import Detector  # noqa: E402
from objdet.metrics import COCO_THRS, evaluate  # noqa: E402
from objdet.restore import estimate_noise  # noqa: E402
from objdet.voc import VOC_CLASSES, load_voc07_test  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", default="data")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--ks", type=float, nargs="+", default=[0.5, 0.7, 0.9, 1.1, 1.3, 1.6])
    ap.add_argument("--out", default="results/denoise_sweep.json")
    args = ap.parse_args()

    eval_ids = {a.image_id for a in load_voc07_test(args.voc, n=500, seed=0)}
    pool = [a for a in load_voc07_test(args.voc) if a.image_id not in eval_ids]
    rng = np.random.default_rng(7)
    anns = [pool[i] for i in rng.choice(len(pool), args.n, replace=False)]
    gts = {a.image_id: (a.boxes, a.labels, a.difficult) for a in anns}
    det = Detector(args.weights)

    res = {}
    for corr in ("gaussian_noise", "low_light"):
        for sev in (2, 4):
            imgs = [corrupt(cv2.imread(str(a.path)), corr, sev, a.image_id) for a in anns]
            sig = [estimate_noise(x) for x in imgs]
            row = {}
            for k in [0.0] + args.ks:
                dets = {}
                for a, x, s in zip(anns, imgs, sig):
                    if k > 0:
                        h = max(1.0, k * s)
                        x = cv2.fastNlMeansDenoisingColored(x, None, h, h, 7, 21)
                    dets[a.image_id] = det.to_voc(det(x, conf=0.001))
                row[k] = round(evaluate(dets, gts, len(VOC_CLASSES), COCO_THRS)["mAP"], 4)
            res[f"{corr}_s{sev}"] = row
            print(corr, sev, row, flush=True)
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
