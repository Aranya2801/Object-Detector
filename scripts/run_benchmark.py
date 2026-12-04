"""Corruption robustness benchmark on VOC07 test.

For every (model, corruption, severity) it runs the detector on the raw
corrupted images and, with --restore, also on the restored ones. Predictions
are cached under results/preds/ so a crashed run picks up where it stopped.

    python scripts/run_benchmark.py --weights yolo11n.pt --n 500 --restore
    python scripts/run_benchmark.py --weights yolov8n.pt yolo11s.pt --n 500

    # the two ablations that made things worse
    python scripts/run_benchmark.py --modes lift sharpen --corruptions low_light motion_blur
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from objdet.corruptions import CORRUPTIONS, corrupt  # noqa: E402
from objdet.detector import Detector  # noqa: E402
from objdet.metrics import COCO_THRS, evaluate  # noqa: E402
from objdet.restore import Gates, restore  # noqa: E402
from objdet.voc import VOC_CLASSES, load_voc07_test  # noqa: E402

# mode name -> restoration settings (None = no restoration)
MODES = {
    "raw": None,
    "restored": Gates(),
    "lift": Gates(lift_dark=True),
    "sharpen": Gates(sharpen_blur=True),
}

FIELDS = ["model", "corruption", "severity", "mode", "mAP50", "mAP50_95",
          "det_ms", "restore_ms", "fired_brighten", "fired_dehaze", "fired_denoise", "fired_sharpen"]


def run_condition(det, anns, corr, sev, mode, cache: Path):
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["dets"].item(), z["meta"].item()
    dets, fired = {}, {"brighten": 0, "dehaze": 0, "denoise": 0, "sharpen": 0}
    t_det = t_res = 0.0
    for ann in anns:
        img = corrupt(cv2.imread(str(ann.path)), corr, sev, ann.image_id)
        if MODES[mode] is not None:
            img, log = restore(img, MODES[mode])
            t_res += log.ms
            for a in log.applied:
                fired[a] += 1
        t0 = time.perf_counter()
        dets[ann.image_id] = det.to_voc(det(img, conf=0.001))
        t_det += (time.perf_counter() - t0) * 1000
    meta = {"det_ms": t_det / len(anns), "restore_ms": t_res / len(anns),
            **{f"fired_{k}": v / len(anns) for k, v in fired.items()}}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, dets=np.array(dets, dtype=object), meta=np.array(meta, dtype=object))
    return dets, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", default=["yolo11n.pt"])
    ap.add_argument("--voc", default="data")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--severities", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--corruptions", nargs="+", default=list(CORRUPTIONS))
    ap.add_argument("--restore", action="store_true", help="shortcut for --modes raw restored")
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    anns = load_voc07_test(args.voc, n=args.n, seed=0)
    gts = {a.image_id: (a.boxes, a.labels, a.difficult) for a in anns}
    out = Path(args.out)
    csv_path = out / "benchmark.csv"
    done = set()
    if csv_path.exists():
        with open(csv_path) as f:
            done = {(r["model"], r["corruption"], r["severity"], r["mode"]) for r in csv.DictReader(f)}
    else:
        out.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()

    conds = [("clean", 0)] + [(c, s) for c in args.corruptions for s in args.severities]
    modes = args.modes or (["raw", "restored"] if args.restore else ["raw"])
    for w in args.weights:
        name = Path(w).stem
        det = Detector(w)
        for corr, sev in conds:
            for mode in modes:
                key = (name, corr, str(sev), mode)
                if key in done:
                    continue
                t0 = time.time()
                cache = out / "preds" / name / f"{corr}_{sev}_{mode}.npz"
                dets, meta = run_condition(det, anns, corr, sev, mode, cache)
                ev = evaluate(dets, gts, len(VOC_CLASSES), iou_thrs=COCO_THRS)
                row = {"model": name, "corruption": corr, "severity": sev, "mode": mode,
                       "mAP50": round(ev["mAP50"], 4), "mAP50_95": round(ev["mAP"], 4),
                       **{k: round(v, 3) for k, v in meta.items()}}
                with open(csv_path, "a", newline="") as f:
                    csv.DictWriter(f, FIELDS).writerow(row)
                print(f"{name:8s} {corr:15s} s{sev} {mode:8s} mAP50={row['mAP50']:.3f} "
                      f"mAP={row['mAP50_95']:.3f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
