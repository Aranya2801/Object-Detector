"""Pick the restoration gate thresholds on a calibration split.

The calibration images are drawn from VOC07 test but are disjoint from the
evaluation subset used in run_benchmark.py (different seed, and the eval ids
are removed explicitly).

Each threshold maximises balanced accuracy between "should fire" and
"should not fire" images, over all 5 severities.

    python scripts/calibrate_gates.py --voc data --n 200
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from objdet.corruptions import CORRUPTIONS, SEVERITIES, corrupt  # noqa: E402
from objdet.restore import estimate_noise, haze_score, mean_luma, sharpness  # noqa: E402
from objdet.voc import load_voc07_test  # noqa: E402


def best_threshold(pos, neg, higher_is_positive=True):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not higher_is_positive:
        pos, neg = -pos, -neg
    cands = np.unique(np.quantile(np.concatenate([pos, neg]), np.linspace(0.01, 0.99, 400)))
    best = (0, None)
    for c in cands:
        bacc = 0.5 * ((pos > c).mean() + (neg <= c).mean())
        if bacc > best[0]:
            best = (bacc, c)
    thr = best[1] if higher_is_positive else -best[1]
    return float(thr), float(best[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", default="data")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--out", default="results/gate_calibration.json")
    args = ap.parse_args()

    eval_ids = {a.image_id for a in load_voc07_test(args.voc, n=args.eval_n, seed=0)}
    pool = [a for a in load_voc07_test(args.voc) if a.image_id not in eval_ids]
    rng = np.random.default_rng(123)
    calib = [pool[i] for i in rng.choice(len(pool), args.n, replace=False)]

    stats = {}  # condition -> list of dicts
    for k, ann in enumerate(calib):
        img = cv2.imread(str(ann.path))
        conds = [("clean", 0)] + [(c, s) for c in CORRUPTIONS for s in SEVERITIES]
        for c, s in conds:
            x = corrupt(img, c, s, ann.image_id)
            luma = mean_luma(x)
            st = {"luma": luma, "haze": haze_score(x), "sharp": sharpness(x),
                  "noise": estimate_noise(x)}
            stats.setdefault(c, []).append(st)
        if k % 50 == 0:
            print(f"{k}/{len(calib)}", flush=True)

    def col(conds, key):
        return [d[key] for c in conds for d in stats[c]]

    others = lambda *skip: [c for c in stats if c not in skip]
    gates = {}
    gates["dark_luma"] = best_threshold(col(["low_light"], "luma"), col(others("low_light"), "luma"),
                                        higher_is_positive=False)
    gates["haze_dark"] = best_threshold(col(["haze"], "haze"), col(others("haze", "low_light"), "haze"))
    # low light is handled by the dark gate, so it's left out here
    gates["noise_sigma"] = best_threshold(col(["gaussian_noise"], "noise"),
                                          col(["clean", "jpeg", "haze", "motion_blur"], "noise"))
    gates["blur_var"] = best_threshold(col(["motion_blur"], "sharp"), col(["clean", "jpeg", "haze"], "sharp"),
                                       higher_is_positive=False)

    summary = {k: {"threshold": round(v[0], 4), "balanced_acc": round(v[1], 4)} for k, v in gates.items()}
    summary["n_images"] = len(calib)
    summary["medians"] = {c: {k: float(np.median([d[k] for d in v])) for k in v[0]} for c, v in stats.items()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in gates}, indent=2))


if __name__ == "__main__":
    main()
